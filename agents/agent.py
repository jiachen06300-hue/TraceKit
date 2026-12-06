#!/usr/bin/env python3
from __future__ import annotations

import asyncio
import inspect
import json
import logging
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any, Awaitable, Callable

import anthropic
import openai

from agents.context_cache import (
    CacheStats,
    apply_anthropic_cache_breakpoints,
    build_runtime_delta_reminder,
    estimate_messages_tokens,
    inject_ephemeral_tail_reminder,
    is_cache_control_unsupported_error,
)
from agents.mcp_client import McpManager
from agents.memory import MemoryPrefetch, format_memories_for_injection, start_memory_prefetch
from agents.prompt import build_system_prompt, get_git_status_short
from agents.sandbox import SandboxRunner, WorkspaceCheckpointManager, WorktreeSandbox
from agents.session import save_folded_session_memory, save_session
from agents.session_memory import (
    FOLD_SESSION_MEMORY_SYSTEM,
    build_anthropic_transcript,
    build_folding_user_prompt,
    build_openai_transcript,
    fallback_folded_memory,
    format_folded_memory,
    parse_folded_memory,
)
from agents.subagent import get_sub_agent_config
from agents.tools import (
    CONCURRENCY_SAFE_TOOLS,
    ToolDef,
    ToolRegistry,
    check_permission,
    execute_tool,
    tool_definitions,
)
from agents.trace import ExecutionTracer
from agents.ui import (
    print_assistant_text,
    print_confirmation,
    print_cost,
    print_divider,
    print_error,
    print_info,
    print_retry,
    print_sub_agent_end,
    print_sub_agent_start,
    print_tool_call,
    print_tool_result,
    start_spinner,
    stop_spinner,
)


def _is_retryable(error: Exception) -> bool:
    status = getattr(error, "status_code", None) or getattr(error, "status", None)
    if status in (429, 503, 529):
        return True
    msg = str(error)
    if "overloaded" in msg or "ECONNRESET" in msg or "ETIMEDOUT" in msg:
        return True
    return False


def _safe_utf8_text(value: object) -> str:
    return str(value).encode("utf-8", errors="replace").decode("utf-8")


def _sanitize_for_utf8(value: Any) -> Any:
    if isinstance(value, str):
        return _safe_utf8_text(value)
    if isinstance(value, list):
        return [_sanitize_for_utf8(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_for_utf8(item) for item in value)
    if isinstance(value, dict):
        return {
            _sanitize_for_utf8(key): _sanitize_for_utf8(item)
            for key, item in value.items()
        }
    return value


async def _with_retry(fn, max_retries: int = 3):
    for attempt in range(max_retries + 1):
        try:
            return await fn()
        except Exception as error:
            if attempt >= max_retries or not _is_retryable(error):
                raise
            delay = min(1000 * (2 ** attempt), 30000) / 1000 + (hash(str(time.time())) % 1000) / 1000
            status = getattr(error, "status_code", None) or getattr(error, "status", None)
            reason = f"HTTP {status}" if status else (getattr(error, "code", None) or "network error")
            print_retry(attempt + 1, max_retries, reason)
            await asyncio.sleep(delay)


MODEL_CONTEXT = {
    "claude-opus-4-6": 200000,
    "claude-sonnet-4-6": 200000,
    "claude-sonnet-4-20250514": 200000,
    "claude-haiku-4-5-20251001": 200000,
    "claude-opus-4-20250514": 200000,
    "gpt-4o": 128000,
    "gpt-4o-mini": 128000,
    "deepseek-chat": 200000,
}


def _get_context_windows(model: str) -> int:
    return MODEL_CONTEXT.get(model, 200000)


# Multi-tier compression constants:
# Normal turns stay append-only for KV cache hits; emergency snip/microcompact only runs near overflow.
EMERGENCY_SNIP_THRESHOLD = 0.80
AUTO_COMPACT_THRESHOLD = 0.70
SNIP_PLACEHOLDER = "[Content snipped - re-read if needed]"
SNIPPABLE_TOOLS = {"read_file", "grep_search", "list_files", "run_shell"}
MICROCOMPACT_IDLE_S = 5 * 60
KEEP_RECENT_RESULTS = 3


def _get_max_output_tokens(model: str) -> int:
    m = model.lower()
    if "opus-4-6" in m:
        return 64000
    if "sonnet-4-6" in m:
        return 32000
    if any(x in m for x in ("opus-4", "sonnet-4", "haiku-4")):
        return 32000
    return 16384


def _to_openai_tools(tools: list[ToolDef]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in tools
    ]


class Agent:
    def __init__(
        self,
        *,
        permission_mode: str = "default",
        model: str = "deepseek-chat",
        api_base: str | None = None,
        anthropic_base_url: str | None = None,
        api_key: str | None = None,
        thinking: bool = False,
        max_cost_usd: float | None = None,
        max_turns: int | None = None,
        confirm_fn: Callable[[str], Awaitable[bool]] | None = None,
        custom_system_prompt: str | None = None,
        custom_tools: list[ToolDef] | None = None,
        custom_tool_executor: Callable[[str, dict], Awaitable[str] | str] | None = None,
        is_sub_agent: bool = False,
        workspace_dir: Path | str | None = None,
        sandbox_mode: str | None = None,
        enable_trace: bool = True,
        enable_checkpoints: bool = True,
        context_window_override: int | None = None,
    ):
        self.permission_mode = permission_mode
        self.thinking = thinking
        self.model = model
        self._api_base = api_base
        self._anthropic_base_url = anthropic_base_url
        self._api_key = api_key
        self.use_openai = bool(api_base)
        self.is_sub_agent = is_sub_agent
        self.tools = list(custom_tools) if custom_tools is not None else list(tool_definitions)
        self._custom_tool_executor = custom_tool_executor
        self.max_cost_usd = max_cost_usd
        self.max_turns = max_turns
        self.confirm_fn = confirm_fn
        self._custom_system_prompt = custom_system_prompt

        window = int(context_window_override) if context_window_override else _get_context_windows(model)
        self.effective_window = max(4096, window - min(20000, window // 5))
        self.session_id = uuid.uuid4().hex[:8]
        self.session_start_time = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

        self.workspace_dir = (Path(workspace_dir) if workspace_dir else Path.cwd()).resolve()
        self._sandbox_runner = SandboxRunner(workspace_dir=self.workspace_dir, mode=sandbox_mode)
        self._checkpoint_manager = (
            WorkspaceCheckpointManager(session_id=self.session_id, workspace_dir=self.workspace_dir)
            if enable_checkpoints and not is_sub_agent
            else None
        )
        self._tracer = ExecutionTracer(
            session_id=self.session_id,
            trace_dir=self.workspace_dir / ".bear" / "traces",
            enabled=enable_trace and not is_sub_agent,
        )

        self.cache_stats = CacheStats()
        self._supports_cache_control = True
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.last_input_token_count = 0
        self.current_turns = 0
        self.last_api_call_time = 0.0

        self._aborted = False
        self._current_task: asyncio.Task | None = None
        self._confirmed_paths: set[str] = set()

        self._pre_plan_mode: str | None = None
        self._plan_file_path: str | None = None
        self._plan_approval_fn: Callable[[str], Any] | None = None
        self._context_cleared: bool = False

        self._thinking_mode = self._resolve_thinking_mode()

        self._output_buffer: list[str] | None = None
        self._turn_output_buffer: list[str] | None = None

        self._read_file_state: dict[str, float] = {}
        self._tool_registry = ToolRegistry(self.tools)

        self._mcp_manager = McpManager()
        self._mcp_initialized = False

        self._already_surfaced_memories: set[str] = set()
        self._session_memory_bytes = 0

        self._anthropic_messages: list[dict[str, Any]] = []
        self._openai_messages: list[dict[str, Any]] = []
        self._last_retrieved_skill_reference: dict[str, Any] | None = None
        self._last_retrieved_skill_hits: list[dict[str, Any]] = []
        self._pending_skill_extraction_window: dict[str, Any] | None = None
        self._background_skill_tasks: set[asyncio.Task] = set()
        self._folded_session_memories: list[dict[str, Any]] = []
        self._fold_last_time: float = 0.0
        self._fold_count: int = 0
        self._tool_error_streak: int = 0
        self._same_tool_repeat_count: int = 0
        self._last_tool_name: str = ""
        self._turn_tool_trajectory: list[dict[str, Any]] = []

        # Build a prefix-stable static system prompt once; dynamic state goes to ephemeral tail reminders.
        self._base_system_prompt = (
            custom_system_prompt
            if custom_system_prompt is not None
            else build_system_prompt(
                include_git_status=False,
                deferred_names_override=self._tool_registry.get_deferred_names(),
            )
        )

        if self.permission_mode == "plan":
            self._plan_file_path = self._generate_plan_file_path()
            self._system_prompt = self._base_system_prompt + self._build_plan_mode_prompt()
        else:
            self._system_prompt = self._base_system_prompt

        if self.use_openai:
            self._openai_client = openai.AsyncOpenAI(base_url=api_base, api_key=api_key)
            self._anthropic_client = None
            self._openai_messages.append({"role": "system", "content": self._system_prompt})
        else:
            kwargs: dict[str, Any] = {}
            if api_key:
                kwargs["api_key"] = api_key
            if anthropic_base_url:
                kwargs["base_url"] = anthropic_base_url
            self._anthropic_client = anthropic.AsyncAnthropic(**kwargs)
            self._openai_client = None

    def _resolve_thinking_mode(self) -> str:
        if not self.thinking:
            return "disabled"
        if not self._model_supports_thinking():
            return "disabled"
        if self._model_supports_adaptive_thinking():
            return "adaptive"
        return "enabled"

    def _model_supports_thinking(self) -> bool:
        m = self.model.lower()
        if "claude-3-" in m or "3-5-" in m or "3-7-" in m:
            return False
        if "claude" in m and any(x in m for x in ("opus", "sonnet", "haiku")):
            return True
        return False

    def _model_supports_adaptive_thinking(self) -> bool:
        m = self.model.lower()
        return "opus-4-6" in m or "sonnet-4-6" in m

    def _generate_plan_file_path(self) -> str:
        d = Path.home() / ".bear" / "plans"
        d.mkdir(parents=True, exist_ok=True)
        return str(d / f"plan-{self.session_id}.md")

    def _build_plan_mode_prompt(self) -> str:
        return f"""

    # Plan Mode Active

    Plan mode is active. You MUST NOT make any edits (except the plan file below), run non-readonly tools, or make any changes to the system.

    ## Plan File: {self._plan_file_path}
    Write your plan incrementally to this file using write_file or edit_file. This is the ONLY file you are allowed to edit.

    ## Workflow
    1. **Explore**: Read code to understand the task. Use read_file, list_files, grep_search.
    2. **Design**: Design your implementation approach. Use the agent tool with type="plan" if the task is complex.
    3. **Write Plan**: Write a structured plan to the plan file including:
       - **Context**: Why this change is needed
       - **Steps**: Implementation steps with critical file paths
       - **Verification**: How to test the changes
    4. **Exit**: Call exit_plan_mode when your plan is ready for user review.

    IMPORTANT: When your plan is complete, you MUST call exit_plan_mode. Do NOT ask the user to approve — exit_plan_mode handles that."""

    @property
    def is_processing(self) -> bool:
        return self._current_task is not None and not self._current_task.done()

    def _build_side_query(self, *, max_tokens: int = 256):
        if self._anthropic_client:
            client = self._anthropic_client
            model = self.model

            async def _sq(system: str, user_message: str) -> str:
                resp = await client.messages.create(
                    model=model,
                    max_tokens=max(1, int(max_tokens)),
                    system=system,
                    messages=[{"role": "user", "content": user_message}],
                )
                text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
                if not text.strip():
                    block_types = [str(getattr(b, "type", "")) for b in getattr(resp, "content", [])]
                    logging.warning(
                        "side_query returned empty Anthropic-compatible response: model=%s stop_reason=%s content_block_types=%s",
                        getattr(resp, "model", model),
                        getattr(resp, "stop_reason", ""),
                        block_types,
                    )
                return text

            return _sq
        if self._openai_client:
            client = self._openai_client
            model = self.model

            async def _sq_openai(system: str, user_message: str) -> str:
                resp = await client.chat.completions.create(
                    model=model,
                    max_tokens=max(1, int(max_tokens)),
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user_message},
                    ],
                )
                if not resp.choices:
                    logging.warning("side_query returned no OpenAI-compatible choices: model=%s", model)
                    return ""
                choice = resp.choices[0]
                content = choice.message.content or ""
                if not content.strip():
                    logging.warning(
                        "side_query returned empty OpenAI-compatible response: model=%s finish_reason=%s",
                        model,
                        getattr(choice, "finish_reason", ""),
                    )
                return content

            return _sq_openai
        return None

    def abort(self) -> None:
        self._aborted = True
        if self._current_task and not self._current_task.done():
            self._current_task.cancel()

    def set_confirm_fn(self, fn: Callable[[str], Awaitable[bool]]) -> None:
        self.confirm_fn = fn

    def set_plan_approval_fn(self, fn: Callable[[str], Any]) -> None:
        self._plan_approval_fn = fn

    def _sync_system_prompt(self, *, rebuild_static: bool = False) -> None:
        """Update system prompt ONLY on explicit mode/skill transitions, preserving KV cache across turns."""
        if self._custom_system_prompt is None and rebuild_static:
            self._base_system_prompt = build_system_prompt(
                include_git_status=False,
                deferred_names_override=self._tool_registry.get_deferred_names(),
            )
        if self.permission_mode == "plan":
            self._system_prompt = self._base_system_prompt + self._build_plan_mode_prompt()
        else:
            self._system_prompt = self._base_system_prompt
        if self.use_openai and self._openai_messages:
            self._openai_messages[0]["content"] = self._system_prompt

    def toggle_plan_mode(self) -> str:
        if self.permission_mode == "plan":
            self.permission_mode = self._pre_plan_mode or "default"
            self._pre_plan_mode = None
            self._plan_file_path = None
            self._sync_system_prompt()
            print_info(f"Exited plan mode -> {self.permission_mode} mode")
            return self.permission_mode
        else:
            self._pre_plan_mode = self.permission_mode
            self.permission_mode = "plan"
            self._plan_file_path = self._generate_plan_file_path()
            self._sync_system_prompt()
            print_info(f"Entered plan mode. Plan file: {self._plan_file_path}")
            return "plan"

    def get_token_usage(self) -> dict[str, Any]:
        stats = self.cache_stats.to_dict()
        # Keep backward-compatible top-level keys (`input`, `output`).
        stats["input"] = self.total_input_tokens
        stats["output"] = self.total_output_tokens
        return stats

    def _effective_input_tokens(self) -> int:
        messages = self._openai_messages[1:] if self.use_openai else self._anthropic_messages
        estimated = estimate_messages_tokens(
            messages,
            system_prompt=self._system_prompt,
            tools=self._get_api_tools(),
        )
        return max(self.last_input_token_count, estimated)

    def _context_utilization(self) -> float:
        if not self.effective_window:
            return 0.0
        return self._effective_input_tokens() / self.effective_window

    def _build_outgoing_reminder(self, *, include_git_delta: bool = False) -> str:
        if self._custom_system_prompt is not None:
            return ""
        git_status = get_git_status_short() if include_git_delta else ""
        return build_runtime_delta_reminder(
            utilization=self._context_utilization(),
            tool_error_streak=self._tool_error_streak,
            same_tool_repeat_count=self._same_tool_repeat_count,
            fold_count=self._fold_count,
            permission_mode=self.permission_mode,
            plan_file_path=self._plan_file_path,
            git_status_summary=git_status,
        )

    def _get_api_tools(self) -> list[ToolDef]:
        return self._tool_registry.get_static_api_tools()

    def _record_tool_outcome(self, tool_name: str, success: bool) -> None:
        if tool_name == self._last_tool_name:
            self._same_tool_repeat_count += 1
        else:
            self._same_tool_repeat_count = 1
        self._last_tool_name = tool_name
        if success:
            self._tool_error_streak = 0
        else:
            self._tool_error_streak += 1

    def _record_fold_event(self) -> None:
        self._fold_last_time = time.time()
        self._fold_count += 1
        self._tool_error_streak = 0
        self._same_tool_repeat_count = 0
        self._last_tool_name = ""

    def _looks_like_tool_failure(self, tool_name: str, raw: str, result: str) -> bool:
        text = f"{raw}\n{result}".lower()
        if any(marker in text for marker in ("error:", "command failed", "python sandbox failed", "denied", "timed out", "timeout")):
            return True
        if tool_name == "compact_context" and "no context compaction" in text:
            return True
        return False

    def _augment_user_message_with_skill_context(self, user_message: str) -> tuple[str, dict[str, Any] | None]:
        try:
            from .skills import format_retrieved_skill_context

            context, top_ref = format_retrieved_skill_context(user_message, limit=3)
        except Exception:
            return user_message, None
        if top_ref and isinstance(top_ref.get("all_hits"), list):
            self._last_retrieved_skill_hits = list(top_ref.get("all_hits") or [])
        if not context.strip():
            return user_message, top_ref
        return f"{user_message}\n\n{context}", top_ref

    def _strip_runtime_injections(self, text: str) -> str:
        cleaned = re.sub(r"\n*<retrieved_skills>.*?</retrieved_skills>\s*", "", str(text or ""), flags=re.DOTALL)
        cleaned = re.sub(r"\n*<system-reminder>.*?</system-reminder>\s*", "", cleaned, flags=re.DOTALL)
        return cleaned.strip()

    def _message_text(self, msg: dict[str, Any]) -> str:
        content = msg.get("content")
        if isinstance(content, str):
            return self._strip_runtime_injections(content)
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "text":
                        parts.append(str(block.get("text") or ""))
                    elif "content" in block and block.get("type") not in {"tool_result", "tool_use"}:
                        parts.append(str(block.get("content") or ""))
            return self._strip_runtime_injections("\n".join(parts))
        return ""

    def _recent_dialog_messages(self, *, max_messages: int = 8) -> list[dict[str, str]]:
        raw_messages = self._openai_messages if self.use_openai else self._anthropic_messages
        out: list[dict[str, str]] = []
        for msg in raw_messages:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role") or "").strip().lower()
            if role not in {"user", "assistant"}:
                continue
            text = self._message_text(msg)
            if text:
                out.append({"role": role, "content": text})
        return out[-max(2, int(max_messages)) :]

    async def _confirm_online_skill_write(self, summary: str) -> bool:
        if self.permission_mode in {"bypassPermissions", "acceptEdits"}:
            return True
        if self.permission_mode in {"plan", "dontAsk"}:
            return False
        if self.confirm_fn is None:
            return False
        print_confirmation(summary)
        try:
            return bool(await self.confirm_fn(summary))
        except Exception:
            return False

    async def _confirm_background_online_skill_write(self, summary: str) -> bool:
        return self.permission_mode in {"bypassPermissions", "acceptEdits"}

    def _online_evolution_enabled(self) -> bool:
        raw = os.environ.get("BEAR_AUTO_SKILL_EVOLUTION", "1").strip().lower()
        return raw not in {"0", "false", "no", "off"}

    def _schedule_background_skill_task(self, coro) -> None:
        if self.permission_mode == "plan":
            try:
                coro.close()
            except Exception:
                pass
            return
        task = asyncio.create_task(coro)
        self._background_skill_tasks.add(task)

        def _done(done_task: asyncio.Task) -> None:
            self._background_skill_tasks.discard(done_task)
            try:
                done_task.result()
            except Exception:
                pass

        task.add_done_callback(_done)

    async def drain_background_skill_tasks(self) -> None:
        tasks = [task for task in self._background_skill_tasks if not task.done()]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    def _pop_pending_skill_extraction_window(self, next_user_feedback: str) -> dict[str, Any] | None:
        pending = self._pending_skill_extraction_window
        self._pending_skill_extraction_window = None
        if not pending:
            return None
        messages = list(pending.get("messages") or [])
        feedback = _safe_utf8_text(next_user_feedback).strip()
        if feedback:
            messages.append({"role": "user", "content": feedback})
        pending["messages"] = messages[-10:]
        pending["next_user_feedback"] = feedback
        return pending

    def _set_pending_skill_extraction_window(
        self,
        *,
        original_user_message: str,
        assistant_text: str,
        retrieved_reference: dict[str, Any] | None,
        trajectory_signals: dict[str, Any] | None = None,
    ) -> None:
        if not original_user_message.strip() or not assistant_text.strip():
            return
        self._pending_skill_extraction_window = {
            "messages": self._recent_dialog_messages(max_messages=8),
            "latest_user": original_user_message,
            "latest_assistant": assistant_text,
            "retrieved_reference": self._compact_retrieved_reference(retrieved_reference),
            "trajectory_signals": trajectory_signals or {},
            "session_id": self.session_id,
        }

    def _compact_retrieved_reference(self, ref: dict[str, Any] | None) -> dict[str, Any] | None:
        if not ref:
            return None
        return {k: v for k, v in ref.items() if k != "all_hits"}

    async def _run_online_skill_evolution(self, window: dict[str, Any], *, interactive_confirm: bool = False) -> None:
        if not self._online_evolution_enabled() or self.permission_mode == "plan":
            return
        messages = list(window.get("messages") or [])
        if not messages:
            return

        side_query = self._build_side_query(max_tokens=2200)
        if side_query is None:
            return

        try:
            from .online_skill_evolution import online_ingest
        except Exception:
            return

        result = await online_ingest(
            messages=messages,
            side_query=side_query,
            retrieved_reference=window.get("retrieved_reference") or None,
            hint=str(window.get("hint") or ""),
            confirm_write=self._confirm_online_skill_write if interactive_confirm else self._confirm_background_online_skill_write,
            target=os.environ.get("BEAR_AUTO_SKILL_TARGET", "project"),
            trajectory_signals=window.get("trajectory_signals") or None,
        )
        self._tracer.emit("skill_evolution", action=result.get("action"), skill=result.get("skill"), ok=result.get("ok"))
        if result.get("ok"):
            if result.get("action") in {"add", "merge"}:
                self._sync_system_prompt(rebuild_static=True)
                print_info(f"Online skill {result.get('action')}: {result.get('skill')}")
        elif result.get("action") not in {"add_denied", "merge_denied"}:
            print_error(f"Online skill evolution failed: {result.get('error') or result}")

    async def _run_skill_usage_tracking(self, original_user_message: str, assistant_text: str) -> None:
        if not self._online_evolution_enabled() or self.permission_mode == "plan":
            return
        hits = list(self._last_retrieved_skill_hits or [])
        if not hits or not assistant_text.strip():
            return
        side_query = self._build_side_query(max_tokens=700)
        try:
            from .online_skill_evolution import judge_retrieved_skill_usage
            from .skills import record_usage_judgments

            judgments = await judge_retrieved_skill_usage(
                hits=hits,
                user_message=original_user_message,
                assistant_text=assistant_text,
                side_query=side_query,
            )
            result = record_usage_judgments(judgments)
            if result.get("pruned"):
                self._sync_system_prompt(rebuild_static=True)
        except Exception:
            return

    async def extract_now(self, hint: str = "") -> dict[str, Any]:
        pending = self._pending_skill_extraction_window
        if not pending:
            return {"ok": False, "error": "no pending online skill extraction window"}
        window = dict(pending)
        window["hint"] = hint
        await self._run_online_skill_evolution(window, interactive_confirm=True)
        self._pending_skill_extraction_window = None
        return {"ok": True}

    def rollback_last_checkpoint(self, checkpoint_id: str | None = None) -> dict[str, Any]:
        if self._checkpoint_manager is None:
            return {"ok": False, "error": "Checkpoints are disabled."}
        res = self._checkpoint_manager.rollback_to(checkpoint_id)
        if res.get("ok"):
            self._read_file_state.clear()
            self._tracer.emit("rollback", **res)
        return res

    async def chat(self, user_message: str) -> None:
        if not self._mcp_initialized and not self.is_sub_agent:
            self._mcp_initialized = True
            try:
                await self._mcp_manager.load_and_connect()
                mcp_defs = self._mcp_manager.get_tool_definitions()
                if mcp_defs:
                    # Register MCP tools in deferred registry so top-level tools prefix stays static,
                    # OR add before first turn when custom_tools wasn't frozen.
                    for d in mcp_defs:
                        d["deferred"] = True
                    self._tool_registry.register_deferred_tools(mcp_defs)
                    self.tools = self.tools + mcp_defs
            except Exception as e:
                print_error(f"MCP init failed: {e}")

        original_user_message = _safe_utf8_text(user_message)
        ready_skill_extraction_window: dict[str, Any] | None = None
        self._last_retrieved_skill_reference = None
        self._last_retrieved_skill_hits = []
        self._turn_tool_trajectory = []

        if not self.is_sub_agent and self._custom_system_prompt is None:
            ready_skill_extraction_window = self._pop_pending_skill_extraction_window(original_user_message)
            user_message, self._last_retrieved_skill_reference = self._augment_user_message_with_skill_context(
                original_user_message
            )
            if self._last_retrieved_skill_hits:
                self._tracer.emit(
                    "skill_retrieve",
                    query_preview=original_user_message[:120],
                    hits=[{"name": h.get("name"), "score": h.get("score")} for h in self._last_retrieved_skill_hits],
                )

        self._aborted = False
        self._turn_output_buffer = []
        self._tracer.emit("turn_start", user_preview=original_user_message[:200], mode=self.permission_mode)
        coro = self._chat_openai(user_message) if self.use_openai else self._chat_anthropic(user_message)
        self._current_task = asyncio.create_task(coro)
        try:
            await self._current_task
        except asyncio.CancelledError:
            self._aborted = True
        finally:
            self._current_task = None

        assistant_text = "".join(self._turn_output_buffer or []).strip()
        self._turn_output_buffer = None
        trajectory_signals = {
            "tool_calls": list(self._turn_tool_trajectory[-12:]),
            "error_count": sum(1 for t in self._turn_tool_trajectory if not t.get("ok")),
            "fold_count": self._fold_count,
        }
        if not self.is_sub_agent and not self._aborted:
            self._schedule_background_skill_task(self._run_skill_usage_tracking(original_user_message, assistant_text))
            if ready_skill_extraction_window:
                self._schedule_background_skill_task(self._run_online_skill_evolution(ready_skill_extraction_window))
            self._set_pending_skill_extraction_window(
                original_user_message=original_user_message,
                assistant_text=assistant_text,
                retrieved_reference=self._last_retrieved_skill_reference,
                trajectory_signals=trajectory_signals,
            )
        if not self.is_sub_agent:
            print_divider()
            self._auto_save()

    async def run_once(self, prompt: str) -> dict[str, Any]:
        self._output_buffer = []
        prev_in = self.total_input_tokens
        prev_out = self.total_output_tokens
        await self.chat(prompt)
        text = "".join(self._output_buffer)
        self._output_buffer = None
        return {
            "text": text,
            "tokens": {
                "input": self.total_input_tokens - prev_in,
                "output": self.total_output_tokens - prev_out,
            },
            "cache_stats": self.cache_stats.to_dict(),
        }

    def _emit_text(self, text: str) -> None:
        text = _safe_utf8_text(text)
        if self._turn_output_buffer is not None:
            self._turn_output_buffer.append(text)
        if self._output_buffer is not None:
            self._output_buffer.append(text)
        else:
            print_assistant_text(text)

    def clear_history(self) -> None:
        self._anthropic_messages = []
        self._openai_messages = []
        self._pending_skill_extraction_window = None
        self._last_retrieved_skill_reference = None
        self._last_retrieved_skill_hits = []
        self._fold_last_time = 0.0
        self._fold_count = 0
        self._tool_error_streak = 0
        self._same_tool_repeat_count = 0
        self._last_tool_name = ""
        if self.use_openai:
            self._openai_messages.append({"role": "system", "content": self._system_prompt})
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.last_input_token_count = 0
        self.cache_stats = CacheStats()
        print_info("Conversation cleared.")

    def show_cost(self) -> None:
        total = self.cache_stats.estimated_cost_usd() if self.cache_stats.api_calls > 0 else self._get_current_cost_usd()
        budget_info = f" / ${self.max_cost_usd} budget" if self.max_cost_usd else ""
        turn_info = f" | Turns: {self.current_turns}/{self.max_turns}" if self.max_turns else ""
        cache_info = (
            f" | Cache: {self.cache_stats.total_cache_read_tokens} read "
            f"({self.cache_stats.cache_hit_rate * 100:.1f}% hit)"
        )
        print_info(
            f"Tokens: {self.total_input_tokens} in / {self.total_output_tokens} out{cache_info}\n"
            f"  Estimated cost: ${total:.4f}{budget_info}{turn_info}"
        )

    def _get_current_cost_usd(self) -> float:
        if self.cache_stats.api_calls > 0:
            return self.cache_stats.estimated_cost_usd()
        return (self.total_input_tokens / 1_000_000) * 3 + (self.total_output_tokens / 1_000_000) * 15

    def _check_budget(self) -> dict[str, Any]:
        if self.max_cost_usd is not None and self._get_current_cost_usd() >= self.max_cost_usd:
            return {"exceeded": True, "reason": f"Cost limit reached (${self._get_current_cost_usd():.4f} >= ${self.max_cost_usd})"}
        if self.max_turns is not None and self.current_turns >= self.max_turns:
            return {"exceeded": True, "reason": f"Turn limit reached ({self.current_turns} >= {self.max_turns})"}
        return {"exceeded": False}

    async def compact(self) -> None:
        compacted = await self._compact_conversation(trigger="manual")
        if not compacted:
            print_info("Nothing to compact yet.")

    def restore_session(self, data: dict) -> None:
        if data.get("anthropicMessages"):
            self._anthropic_messages = self._normalize_anthropic_messages(_sanitize_for_utf8(data["anthropicMessages"]))
        if data.get("openaiMessages"):
            self._openai_messages = _sanitize_for_utf8(data["openaiMessages"])
        if isinstance(data.get("foldedSessionMemories"), list):
            self._folded_session_memories = _sanitize_for_utf8(data["foldedSessionMemories"])
        print_info(f"Session restored ({self._get_message_count()} messages).")

    def _normalize_anthropic_messages(self, messages: list[dict]) -> list[dict]:
        role_normalized = []
        for msg in messages:
            copied = dict(msg)
            content = copied.get("content")
            if copied.get("role") == "user" and isinstance(content, list):
                if any(isinstance(block, dict) and block.get("type") == "tool_use" for block in content):
                    copied["role"] = "assistant"
            role_normalized.append(copied)

        normalized = []
        i = 0
        while i < len(role_normalized):
            msg = role_normalized[i]
            tool_use_ids = self._anthropic_tool_use_ids(msg)
            if not tool_use_ids:
                normalized.append(msg)
                i += 1
                continue

            next_msg = role_normalized[i + 1] if i + 1 < len(role_normalized) else None
            result_ids = self._anthropic_tool_result_ids(next_msg) if next_msg else set()
            if tool_use_ids.issubset(result_ids):
                normalized.append(msg)
                normalized.append(next_msg)
                i += 2
                continue

            i += 1
        return normalized

    @staticmethod
    def _anthropic_tool_use_ids(msg: dict | None) -> set[str]:
        if not msg or msg.get("role") != "assistant" or not isinstance(msg.get("content"), list):
            return set()
        return {
            block.get("id")
            for block in msg["content"]
            if isinstance(block, dict) and block.get("type") == "tool_use" and block.get("id")
        }

    @staticmethod
    def _anthropic_tool_result_ids(msg: dict | None) -> set[str]:
        if not msg or msg.get("role") != "user" or not isinstance(msg.get("content"), list):
            return set()
        return {
            block.get("tool_use_id")
            for block in msg["content"]
            if isinstance(block, dict) and block.get("type") == "tool_result" and block.get("tool_use_id")
        }

    def _get_message_count(self) -> int:
        return len(self._openai_messages) if self.use_openai else len(self._anthropic_messages)

    def _auto_save(self) -> None:
        try:
            save_session(self.session_id, {
                "metadata": {
                    "id": self.session_id,
                    "model": self.model,
                    "cwd": str(self.workspace_dir),
                    "startTime": self.session_start_time,
                    "messageCount": self._get_message_count(),
                    "cacheStats": self.cache_stats.to_dict(),
                },
                "anthropicMessages": _sanitize_for_utf8(self._anthropic_messages) if not self.use_openai else None,
                "openaiMessages": _sanitize_for_utf8(self._openai_messages) if self.use_openai else None,
                "foldedSessionMemories": _sanitize_for_utf8(self._folded_session_memories),
            })
        except Exception:
            pass

    async def _check_and_compact(self) -> None:
        if self._effective_input_tokens() > self.effective_window * AUTO_COMPACT_THRESHOLD:
            print_info("Context window filling up, compacting conversation...")
            await self._compact_conversation(trigger="auto")

    async def _compact_conversation(self, *, trigger: str = "manual") -> bool:
        if self.use_openai:
            compacted = await self._compact_openai(trigger=trigger)
        else:
            compacted = await self._compact_anthropic(trigger=trigger)
        if compacted:
            print_info("Conversation compacted.")
        return compacted

    async def _compact_anthropic(self, *, trigger: str) -> bool:
        if len(self._anthropic_messages) < 4:
            return False

        transcript = build_anthropic_transcript(_sanitize_for_utf8(self._anthropic_messages))
        if not transcript.strip():
            return False
        memory = await self._generate_folded_session_memory(transcript)
        self._record_folded_session_memory(trigger, memory)
        self._record_fold_event()
        self._read_file_state.clear()
        self._anthropic_messages = [{"role": "user", "content": format_folded_memory(memory)}]
        self.last_input_token_count = 0
        self._tracer.emit("memory_fold", trigger=trigger, fold_count=self._fold_count)
        return True

    async def _compact_openai(self, *, trigger: str) -> bool:
        if len(self._openai_messages) < 4:
            return False
        system_msg = self._openai_messages[0]
        transcript = build_openai_transcript(_sanitize_for_utf8(self._openai_messages))
        if not transcript.strip():
            return False
        memory = await self._generate_folded_session_memory(transcript)
        self._record_folded_session_memory(trigger, memory)
        self._record_fold_event()
        self._read_file_state.clear()
        self._openai_messages = [
            system_msg,
            {"role": "user", "content": format_folded_memory(memory)},
        ]
        self.last_input_token_count = 0
        self._tracer.emit("memory_fold", trigger=trigger, fold_count=self._fold_count)
        return True

    async def _generate_folded_session_memory(self, transcript: str) -> dict[str, Any]:
        side_query = self._build_side_query(max_tokens=6000)
        if side_query is None:
            return fallback_folded_memory(transcript)
        try:
            raw = await side_query(FOLD_SESSION_MEMORY_SYSTEM, build_folding_user_prompt(transcript))
            return parse_folded_memory(raw)
        except Exception:
            return fallback_folded_memory(transcript)

    def _record_folded_session_memory(self, trigger: str, memory: dict[str, Any]) -> None:
        record = {
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "trigger": trigger,
            "session_id": self.session_id,
            **memory,
        }
        self._folded_session_memories.append(record)
        try:
            save_folded_session_memory(self.session_id, _sanitize_for_utf8(record))
        except Exception:
            pass

    def _run_compression_pipeline(self) -> None:
        """Emergency-only historical message trimming above 80% window.

        Normal turns avoid mutating earlier messages so the LLM KV cache prefix stays intact.
        """
        utilization = self._context_utilization()
        if utilization < EMERGENCY_SNIP_THRESHOLD:
            return
        if self.use_openai:
            self._snip_stale_results_openai()
            self._microcompact_openai()
        else:
            self._snip_stale_results_anthropic()
            self._microcompact_anthropic()

    def _snip_stale_results_anthropic(self) -> None:
        results = []
        for mindex, msg in enumerate(self._anthropic_messages):
            if msg.get("role") != "user" or not isinstance(msg.get("content"), list):
                continue
            for bindex, block in enumerate(msg["content"]):
                if (
                    isinstance(block, dict)
                    and block.get("type") == "tool_result"
                    and isinstance(block.get("content"), str)
                    and block["content"] != SNIP_PLACEHOLDER
                ):
                    tool_use_id = block.get("tool_use_id")
                    tool_info = self._find_tool_use_by_id(str(tool_use_id or ""))
                    if tool_info and tool_info["name"] in SNIPPABLE_TOOLS:
                        results.append(
                            {
                                "mindex": mindex,
                                "bindex": bindex,
                                "name": tool_info["name"],
                                "file_path": tool_info.get("input", {}).get("file_path"),
                            }
                        )

        if len(results) <= KEEP_RECENT_RESULTS:
            return

        to_snip = set()
        seen_files: dict[str, list[int]] = {}
        for i, r in enumerate(results):
            if r["name"] == "read_file" and r.get("file_path"):
                seen_files.setdefault(r["file_path"], []).append(i)
        for indices in seen_files.values():
            if len(indices) > 1:
                for j in indices[:-1]:
                    to_snip.add(j)

        snip_before = len(results) - KEEP_RECENT_RESULTS
        for i in range(snip_before):
            to_snip.add(i)

        for idx in to_snip:
            r = results[idx]
            self._anthropic_messages[r["mindex"]]["content"][r["bindex"]]["content"] = SNIP_PLACEHOLDER

    def _snip_stale_results_openai(self) -> None:
        tool_msgs = [
            i
            for i, msg in enumerate(self._openai_messages)
            if msg.get("role") == "tool" and isinstance(msg.get("content"), str) and msg["content"] != SNIP_PLACEHOLDER
        ]
        if len(tool_msgs) <= KEEP_RECENT_RESULTS:
            return
        for i in range(len(tool_msgs) - KEEP_RECENT_RESULTS):
            self._openai_messages[tool_msgs[i]]["content"] = SNIP_PLACEHOLDER

    def _microcompact_anthropic(self) -> None:
        if not self.last_api_call_time or (time.time() - self.last_api_call_time) < MICROCOMPACT_IDLE_S:
            return
        all_results = []
        for mindex, msg in enumerate(self._anthropic_messages):
            if msg.get("role") != "user" or not isinstance(msg.get("content"), list):
                continue
            for bindex, block in enumerate(msg["content"]):
                if (
                    isinstance(block, dict)
                    and block.get("type") == "tool_result"
                    and isinstance(block.get("content"), str)
                    and block["content"] not in (SNIP_PLACEHOLDER, "[Old result cleared]")
                ):
                    all_results.append((mindex, bindex))
        for i in range(max(0, len(all_results) - KEEP_RECENT_RESULTS)):
            mi, bi = all_results[i]
            self._anthropic_messages[mi]["content"][bi]["content"] = "[Old result cleared]"

    def _microcompact_openai(self) -> None:
        if not self.last_api_call_time or (time.time() - self.last_api_call_time) < MICROCOMPACT_IDLE_S:
            return
        tool_msgs = [
            i
            for i, msg in enumerate(self._openai_messages)
            if msg.get("role") == "tool"
            and isinstance(msg.get("content"), str)
            and msg["content"] not in (SNIP_PLACEHOLDER, "[Old result cleared]")
        ]
        for i in range(max(0, len(tool_msgs) - KEEP_RECENT_RESULTS)):
            self._openai_messages[tool_msgs[i]]["content"] = "[Old result cleared]"

    def _find_tool_use_by_id(self, tool_use_id: str) -> dict | None:
        for msg in self._anthropic_messages:
            if msg.get("role") != "assistant" or not isinstance(msg.get("content"), list):
                continue
            for block in msg["content"]:
                if isinstance(block, dict) and block.get("type") == "tool_use" and block.get("id") == tool_use_id:
                    return {"name": block["name"], "input": block.get("input", {})}
        return None

    def _persist_large_result(self, tool_name: str, result: str) -> str:
        """Offload oversized tool results at ingestion time so history stays immutable (KV-cache safe)."""
        THRESHOLD = 16 * 1024  # 16 KB
        encoded_len = len(result.encode())
        if encoded_len <= THRESHOLD:
            return result

        d = self.workspace_dir / ".bear" / "artifacts" / "tool-results"
        d.mkdir(parents=True, exist_ok=True)
        filename = f"{int(time.time() * 1000)}-{tool_name}.txt"
        filepath = d / filename
        filepath.write_text(result, encoding="utf-8")

        lines = result.split("\n")
        head = "\n".join(lines[:100])
        tail = "\n".join(lines[-30:]) if len(lines) > 130 else ""
        error_lines = [l for l in lines if any(k in l.lower() for k in ("error", "exception", "traceback", "failed"))][:15]
        size_kb = encoded_len / 1024

        parts = [
            f"[Result offloaded ({size_kb:.1f} KB, {len(lines)} lines) -> {filepath}. Use `read_file` or `run_python_sandbox` for full inspection.]",
            f"\nHead (first 100 lines):\n{head}",
        ]
        if error_lines:
            parts.append("\nError highlights:\n" + "\n".join(error_lines))
        if tail:
            parts.append(f"\nTail (last 30 lines):\n{tail}")
        return "\n".join(parts)

    async def _execute_tool_call(self, name: str, inp: dict) -> str:
        t0 = time.perf_counter()
        raw = await self._dispatch_tool_call(name, inp)
        dur_ms = round((time.perf_counter() - t0) * 1000, 2)
        ok = not self._looks_like_tool_failure(name, raw, raw)
        self._turn_tool_trajectory.append({"tool": name, "ok": ok, "duration_ms": dur_ms})
        self._tracer.emit("tool_call", tool=name, ok=ok, duration_ms=dur_ms, output_chars=len(str(raw)))
        return raw

    async def _dispatch_tool_call(self, name: str, inp: dict) -> str:
        if name == "compact_context":
            return await self._execute_compact_context_tool(inp)
        if name in ("enter_plan_mode", "exit_plan_mode"):
            return await self._execute_plan_mode_tool(name)
        if name == "agent":
            return await self._execute_agent_tool(inp)
        if name == "batch_agents":
            return await self._execute_batch_agents_tool(inp)
        if name == "skill":
            return await self._execute_skill_tool(inp)
        if name == "call_deferred_tool":
            return await self._execute_deferred_tool(inp)
        if self._mcp_manager.is_mcp_tool(name):
            return await self._mcp_manager.call_tool(name, inp)
        if self._custom_tool_executor is not None and not any(
            t["name"] == name for t in tool_definitions
        ):
            out = self._custom_tool_executor(name, inp)
            if inspect.isawaitable(out):
                out = await out
            return str(out)
        result = await execute_tool(
            name,
            inp,
            self._read_file_state,
            workspace_dir=self.workspace_dir,
            sandbox_runner=self._sandbox_runner,
            checkpoint_manager=self._checkpoint_manager,
            tool_registry=self._tool_registry,
        )
        if name in {"skill_create", "skill_evolve"}:
            try:
                parsed = json.loads(result)
                if isinstance(parsed, dict) and parsed.get("ok"):
                    self._sync_system_prompt(rebuild_static=True)
            except Exception:
                pass
        return result

    async def _execute_deferred_tool(self, inp: dict) -> str:
        tool_name = str(inp.get("tool_name") or "").strip()
        args = inp.get("arguments") if isinstance(inp.get("arguments"), dict) else {}
        if not tool_name:
            return "Error: tool_name is required for call_deferred_tool."
        if self._mcp_manager.is_mcp_tool(tool_name):
            return await self._mcp_manager.call_tool(tool_name, args)
        deferred = self._tool_registry.get_deferred_tool(tool_name)
        if deferred is None:
            return f"Unknown deferred tool: {tool_name}. Use `tool_search` to discover available deferred tools."
        return await self._dispatch_tool_call(tool_name, args)

    async def _execute_compact_context_tool(self, inp: dict) -> str:
        reason = str(inp.get("reason") or "").strip()
        compacted = await self._compact_conversation(trigger="tool")
        if not compacted:
            self._record_tool_outcome("compact_context", False)
            return "No context compaction was performed because there is not enough conversation history yet."
        self._record_tool_outcome("compact_context", True)
        self._context_cleared = True
        suffix = f"\nReason: {reason}" if reason else ""
        return (
            "Context compacted into structured session memory with evidence ledger. "
            "Continue from the folded memory now present in the conversation context."
            f"{suffix}"
        )

    async def _execute_skill_tool(self, inp: dict) -> str:
        from .skills import execute_skill

        result = execute_skill(inp.get("skill_name", ""), inp.get("args", ""))
        if not result:
            return f"Unknown skill: {inp.get('skill_name', '')}"

        if result["context"] == "fork":
            tools = (
                [t for t in self.tools if t["name"] in result["allowed_tools"]]
                if result.get("allowed_tools")
                else [t for t in self.tools if t["name"] not in {"agent", "batch_agents"}]
            )
            print_sub_agent_start("skill-fork", inp.get("skill_name", ""))
            sub_agent = Agent(
                model=self.model,
                api_base=self._api_base,
                anthropic_base_url=self._anthropic_base_url,
                api_key=self._api_key,
                custom_system_prompt=result["prompt"],
                custom_tools=tools,
                custom_tool_executor=self._custom_tool_executor,
                is_sub_agent=True,
                workspace_dir=self.workspace_dir,
                sandbox_mode=self._sandbox_runner.mode,
                max_turns=min(self.max_turns or 15, 15),
                permission_mode="plan" if self.permission_mode == "plan" else "bypassPermissions",
            )
            try:
                sub_result = await sub_agent.run_once(inp.get("args") or "Execute this skill task.")
                self.total_input_tokens += sub_result["tokens"]["input"]
                self.total_output_tokens += sub_result["tokens"]["output"]
                print_sub_agent_end("skill-fork", inp.get("skill_name", ""))
                return sub_result["text"] or "(Skill produced no output)"
            except Exception as e:
                print_sub_agent_end("skill-fork", inp.get("skill_name", ""))
                return f"Skill fork error: {e}"

        return f'[Skill "{inp.get("skill_name", "")}" activated]\n\n{result["prompt"]}'

    async def _execute_plan_mode_tool(self, name: str) -> str:
        if name == "enter_plan_mode":
            if self.permission_mode == "plan":
                return "Already in plan mode."
            self._pre_plan_mode = self.permission_mode
            self.permission_mode = "plan"
            self._plan_file_path = self._generate_plan_file_path()
            self._sync_system_prompt()
            print_info("Entered plan mode (read-only). Plan file: " + self._plan_file_path)
            return (
                f"Entered plan mode. You are now in read-only mode.\n\n"
                f"Your plan file: {self._plan_file_path}\n"
                "Write your plan to this file. This is the only file you can edit.\n\n"
                "When your plan is complete, call exit_plan_mode."
            )
        if name == "exit_plan_mode":
            if self.permission_mode != "plan":
                return "Not in plan mode."
            plan_content = "(No plan file found)"
            if self._plan_file_path and Path(self._plan_file_path).exists():
                try:
                    plan_content = Path(self._plan_file_path).read_text(encoding="utf-8")
                except Exception:
                    plan_content = f"(Failed to read plan file: {self._plan_file_path})"

            if self._plan_approval_fn:
                maybe_res = self._plan_approval_fn(plan_content)
                result = await maybe_res if inspect.isawaitable(maybe_res) else maybe_res
                choice = (result or {}).get("choice", "manual-execute")

                if choice == "keep-planning":
                    feedback = (result or {}).get("feedback") or "Please revise the plan."
                    return (
                        "User rejected the plan and wants to keep planning.\n\n"
                        f"User feedback: {feedback}\n\n"
                        "Please revise your plan based on this feedback. When done, call exit_plan_mode again."
                    )

                if choice in ("clear-and-execute", "execute"):
                    target_mode = "acceptEdits"
                else:
                    target_mode = self._pre_plan_mode or "default"

                self.permission_mode = target_mode
                self._pre_plan_mode = None
                saved_plan_path = self._plan_file_path
                self._plan_file_path = None
                self._sync_system_prompt()

                if choice == "clear-and-execute":
                    self._clear_history_keep_system()
                    self._context_cleared = True
                    print_info(f"Plan approved. Context cleared, executing in {target_mode} mode.")
                    return (
                        f"User approved the plan. Context was cleared. Permission mode: {target_mode}\n\n"
                        f"Plan file: {saved_plan_path}\n\n"
                        f"## Approved Plan:\n{plan_content}\n\n"
                        "Proceed with implementation."
                    )
                print_info(f"Plan approved. Executing in {target_mode} mode.")
                return (
                    f"User approved the plan. Permission mode: {target_mode}\n\n"
                    f"## Approved Plan:\n{plan_content}\n\n"
                    "Proceed with implementation."
                )

            self.permission_mode = self._pre_plan_mode or "default"
            self._pre_plan_mode = None
            self._plan_file_path = None
            self._sync_system_prompt()
            print_info("Exited plan mode. Restored to " + self.permission_mode + " mode.")
            return f"Exited plan mode. Permission mode restored to: {self.permission_mode}\n\n## Your Plan:\n{plan_content}"

        return f"Unknown plan mode tool: {name}"

    def _clear_history_keep_system(self) -> None:
        self._anthropic_messages = []
        self._openai_messages = []
        if self.use_openai:
            self._openai_messages.append({"role": "system", "content": self._system_prompt})
        self.last_input_token_count = 0
        self._fold_last_time = 0.0
        self._fold_count = 0
        self._tool_error_streak = 0
        self._same_tool_repeat_count = 0
        self._last_tool_name = ""

    async def _run_single_subagent(self, inp: dict) -> dict[str, Any]:
        agent_type = inp.get("type", "general")
        description = inp.get("description", "sub-agent task")
        prompt = inp.get("prompt", "")
        isolation = str(inp.get("isolation") or "shared").strip().lower()
        apply_changes = bool(inp.get("apply_changes", False))

        print_sub_agent_start(agent_type, description)
        config = get_sub_agent_config(agent_type, available_tools=self.tools)

        wt_sandbox = WorktreeSandbox(repo_dir=self.workspace_dir) if isolation == "worktree" else None
        wt_info: dict[str, Any] | None = None
        target_workspace = self.workspace_dir

        if wt_sandbox is not None and agent_type not in {"explore", "plan"}:
            wt_info = wt_sandbox.create(description)
            if wt_info.get("ok"):
                target_workspace = Path(wt_info["path"])
            else:
                wt_sandbox = None

        sub_agent = Agent(
            model=self.model,
            api_base=self._api_base,
            anthropic_base_url=self._anthropic_base_url,
            api_key=self._api_key,
            custom_system_prompt=config["system_prompt"],
            custom_tools=config["tools"],
            custom_tool_executor=self._custom_tool_executor,
            is_sub_agent=True,
            workspace_dir=target_workspace,
            sandbox_mode=self._sandbox_runner.mode,
            max_turns=min(self.max_turns or 15, 15),
            permission_mode="plan" if self.permission_mode == "plan" else "bypassPermissions",
        )
        try:
            result = await sub_agent.run_once(prompt)
            self.total_input_tokens += result["tokens"]["input"]
            self.total_output_tokens += result["tokens"]["output"]
            diff_data: dict[str, Any] = {}
            applied: dict[str, Any] = {}
            if wt_sandbox is not None and wt_info and wt_info.get("ok"):
                wt_path = Path(wt_info["path"])
                diff_data = wt_sandbox.diff_summary(wt_path)
                if apply_changes and (diff_data.get("stat") or diff_data.get("status")):
                    applied = wt_sandbox.apply_patch_to_main(wt_path)
                wt_sandbox.remove(wt_path)

            print_sub_agent_end(agent_type, description)
            return {
                "ok": True,
                "type": agent_type,
                "description": description,
                "isolation": "worktree" if (wt_info and wt_info.get("ok")) else "shared",
                "text": result["text"] or "(Sub-agent produced no output)",
                "tokens": result["tokens"],
                "diff": diff_data,
                "applied": applied,
            }
        except Exception as e:
            if wt_sandbox is not None and wt_info and wt_info.get("ok"):
                wt_sandbox.remove(Path(wt_info["path"]))
            print_sub_agent_end(agent_type, description)
            return {
                "ok": False,
                "type": agent_type,
                "description": description,
                "error": str(e),
                "text": f"Sub-agent error: {e}",
            }

    async def _execute_agent_tool(self, inp: dict) -> str:
        res = await self._run_single_subagent(inp)
        if res.get("diff") and (res["diff"].get("stat") or res["diff"].get("status")):
            return json.dumps(
                {
                    "summary": res["text"],
                    "isolation": res.get("isolation"),
                    "diff_stat": res["diff"].get("stat", ""),
                    "status": res["diff"].get("status", ""),
                    "applied": res.get("applied", {}),
                },
                ensure_ascii=False,
                indent=2,
            )
        return res["text"]

    async def _execute_batch_agents_tool(self, inp: dict) -> str:
        tasks = inp.get("tasks")
        if not isinstance(tasks, list) or not tasks:
            return "Error: `tasks` must be a non-empty array of sub-agent specs."
        t0 = time.perf_counter()
        results = await asyncio.gather(*[self._run_single_subagent(t) for t in tasks if isinstance(t, dict)])
        dur_ms = round((time.perf_counter() - t0) * 1000, 2)
        self._tracer.emit("subagent_batch", count=len(results), duration_ms=dur_ms)
        return json.dumps({"count": len(results), "duration_ms": dur_ms, "results": results}, ensure_ascii=False, indent=2)

    # ─── Anthropic backend ─────────────────────────────────────────────

    async def _chat_anthropic(self, user_message: str) -> None:
        self._anthropic_messages = self._normalize_anthropic_messages(_sanitize_for_utf8(self._anthropic_messages))
        user_message = _safe_utf8_text(user_message)
        self._anthropic_messages.append({"role": "user", "content": user_message})

        memory_prefetch: MemoryPrefetch | None = None
        if not self.is_sub_agent and self._custom_system_prompt is None:
            sq = self._build_side_query()
            if sq:
                memory_prefetch = start_memory_prefetch(
                    user_message,
                    sq,
                    self._already_surfaced_memories,
                    self._session_memory_bytes,
                )

        turn_idx = 0
        while True:
            if self._aborted:
                break
            turn_idx += 1
            self._run_compression_pipeline()

            if memory_prefetch and memory_prefetch.settled and not memory_prefetch.consumed:
                memory_prefetch.consumed = True
                try:
                    memories = memory_prefetch.task.result()
                    if memories:
                        injection_text = _safe_utf8_text(format_memories_for_injection(memories))
                        # Append as a new tail user block/message rather than mutating old history if already past turn 1.
                        last = self._anthropic_messages[-1] if self._anthropic_messages else None
                        if last and last.get("role") == "user":
                            content = last.get("content", "")
                            if isinstance(content, str):
                                last["content"] = content + "\n\n" + injection_text
                            elif isinstance(content, list):
                                content.append({"type": "text", "text": injection_text})
                        else:
                            self._anthropic_messages.append({"role": "user", "content": injection_text})
                        for m in memories:
                            self._already_surfaced_memories.add(m.path)
                            self._session_memory_bytes += m.size
                except Exception:
                    pass

            if not self.is_sub_agent:
                start_spinner()

            early_executions: dict[str, asyncio.Task] = {}

            def _on_tool_block(block: dict):
                if block["name"] in CONCURRENCY_SAFE_TOOLS:
                    perm = check_permission(
                        block["name"],
                        block["input"],
                        self.permission_mode,
                        self._plan_file_path,
                        workspace_dir=self.workspace_dir,
                    )
                    if perm["action"] == "allow":
                        task = asyncio.create_task(self._execute_tool_call(block["name"], block["input"]))
                        early_executions[block["id"]] = task

            t_llm = time.perf_counter()
            response = await self._call_anthropic_stream(
                on_tool_block_complete=_on_tool_block,
                include_git_delta=(turn_idx > 1 and self._last_tool_name in {"write_file", "edit_file", "run_shell"}),
            )
            llm_ms = round((time.perf_counter() - t_llm) * 1000, 2)
            if not self.is_sub_agent:
                stop_spinner()

            self.last_api_call_time = time.time()
            usage_rec = self.cache_stats.record_anthropic_usage(response.usage)
            self.total_input_tokens += usage_rec["total_input"]
            self.total_output_tokens += usage_rec["output"]
            self.last_input_token_count = usage_rec["total_input"]
            self._tracer.emit(
                "llm_call",
                backend="anthropic",
                model=self.model,
                duration_ms=llm_ms,
                total_input_tokens=usage_rec["total_input"],
                cache_read_tokens=usage_rec["cache_read"],
                cache_creation_tokens=usage_rec["cache_creation"],
                output_tokens=usage_rec["output"],
            )

            tool_uses = [b for b in response.content if b.type == "tool_use"]
            self._anthropic_messages.append({
                "role": "assistant",
                "content": [self._block_to_dict(b) for b in response.content],
            })

            if not tool_uses:
                if not self.is_sub_agent:
                    print_cost(
                        self.total_input_tokens,
                        self.total_output_tokens,
                        cache_read_tokens=self.cache_stats.total_cache_read_tokens,
                        cache_creation_tokens=self.cache_stats.total_cache_creation_tokens,
                    )
                break

            self.current_turns += 1
            budget = self._check_budget()
            if budget["exceeded"]:
                print_info(f"Budget exceeded: {budget['reason']}")
                self._anthropic_messages.append({
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": tu.id,
                            "content": f"Tool execution skipped: {budget['reason']}",
                        }
                        for tu in tool_uses
                    ],
                })
                break

            tool_results: list[dict] = []
            context_break = False

            for tu in tool_uses:
                if context_break or self._aborted:
                    break
                inp = dict(tu.input) if hasattr(tu.input, "items") else tu.input
                print_tool_call(tu.name, inp)

                early_task = early_executions.get(tu.id)
                if early_task:
                    try:
                        raw = await early_task
                    except Exception as e:
                        raw = f"Error executing tool: {e}"
                    raw = _safe_utf8_text(raw)
                    res = self._persist_large_result(tu.name, raw)
                    print_tool_result(tu.name, res)
                    self._record_tool_outcome(tu.name, not self._looks_like_tool_failure(tu.name, raw, res))
                    tool_results.append({"type": "tool_result", "tool_use_id": tu.id, "content": res})
                    continue

                perm = check_permission(
                    tu.name,
                    inp,
                    self.permission_mode,
                    self._plan_file_path,
                    workspace_dir=self.workspace_dir,
                )
                if perm["action"] == "deny":
                    print_info(f"Denied: {perm.get('message', '')}")
                    self._record_tool_outcome(tu.name, False)
                    tool_results.append({
                        "type": "tool_result",
                        "tool_use_id": tu.id,
                        "content": f"Action denied: {perm.get('message', '')}",
                    })
                    continue

                if perm["action"] == "confirm" and perm.get("message") and perm["message"] not in self._confirmed_paths:
                    confirmed = await self._confirm_dangerous(perm["message"])
                    if not confirmed:
                        self._record_tool_outcome(tu.name, False)
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": tu.id,
                            "content": "User denied this action.",
                        })
                        continue
                    self._confirmed_paths.add(perm["message"])

                try:
                    raw = await self._execute_tool_call(tu.name, inp)
                except Exception as e:
                    raw = f"Error executing tool: {e}"
                raw = _safe_utf8_text(raw)
                res = self._persist_large_result(tu.name, raw)
                print_tool_result(tu.name, res)
                self._record_tool_outcome(tu.name, not self._looks_like_tool_failure(tu.name, raw, res))

                if self._context_cleared:
                    self._context_cleared = False
                    self._anthropic_messages.append({"role": "user", "content": res})
                    context_break = True
                    break

                tool_results.append({"type": "tool_result", "tool_use_id": tu.id, "content": res})

            if not context_break and tool_results:
                self._anthropic_messages.append({"role": "user", "content": tool_results})

            self._context_cleared = False
            await self._check_and_compact()

    @staticmethod
    def _block_to_dict(block) -> dict:
        if block.type == "text":
            return {"type": "text", "text": _safe_utf8_text(block.text)}
        if block.type == "tool_use":
            raw_input = dict(block.input) if hasattr(block.input, "items") else block.input
            return {
                "type": "tool_use",
                "id": _safe_utf8_text(block.id),
                "name": _safe_utf8_text(block.name),
                "input": _sanitize_for_utf8(raw_input),
            }
        return {"type": _safe_utf8_text(block.type)}

    async def _call_anthropic_stream(self, on_tool_block_complete=None, *, include_git_delta: bool = False):
        async def _do():
            max_output = _get_max_output_tokens(self.model)
            reminder = self._build_outgoing_reminder(include_git_delta=include_git_delta)
            outgoing_msgs = inject_ephemeral_tail_reminder(self._anthropic_messages, reminder)
            static_tools = self._get_api_tools()

            sys_payload, tools_payload, msgs_payload = apply_anthropic_cache_breakpoints(
                system_prompt=_safe_utf8_text(self._system_prompt),
                tools=_sanitize_for_utf8(static_tools),
                messages=_sanitize_for_utf8(outgoing_msgs),
                enable_cache=self._supports_cache_control,
            )

            create_params: dict[str, Any] = {
                "model": self.model,
                "max_tokens": max_output if self._thinking_mode != "disabled" else 16384,
                "system": sys_payload,
                "tools": tools_payload,
                "messages": msgs_payload,
            }
            if self._thinking_mode in ("adaptive", "enabled"):
                create_params["thinking"] = {"type": "enabled", "budget_tokens": max_output - 1}

            first_text = True
            tool_blocks_by_index: dict[int, dict] = {}

            try:
                stream_cm = self._anthropic_client.messages.stream(**create_params)
            except Exception as exc:
                if self._supports_cache_control and is_cache_control_unsupported_error(exc):
                    self._supports_cache_control = False
                    create_params["system"] = _safe_utf8_text(self._system_prompt)
                    create_params["tools"] = _sanitize_for_utf8(static_tools)
                    create_params["messages"] = _sanitize_for_utf8(outgoing_msgs)
                    stream_cm = self._anthropic_client.messages.stream(**create_params)
                else:
                    raise

            try:
                async with stream_cm as stream:
                    async for event in stream:
                        if not hasattr(event, "type"):
                            continue
                        if event.type == "content_block_start":
                            cb = getattr(event, "content_block", None)
                            if cb and getattr(cb, "type", None) == "tool_use":
                                tool_blocks_by_index[event.index] = {
                                    "id": cb.id,
                                    "name": cb.name,
                                    "input_json": "",
                                }
                        elif event.type == "content_block_delta":
                            delta = event.delta
                            if hasattr(delta, "text"):
                                if first_text:
                                    stop_spinner()
                                    self._emit_text("\n")
                                    first_text = False
                                self._emit_text(delta.text)
                            elif hasattr(delta, "thinking"):
                                if first_text:
                                    stop_spinner()
                                    self._emit_text("\n  [thinking] ")
                                    first_text = False
                                self._emit_text(delta.thinking)
                            elif hasattr(delta, "partial_json"):
                                tb = tool_blocks_by_index.get(event.index)
                                if tb:
                                    tb["input_json"] += _safe_utf8_text(delta.partial_json)
                        elif event.type == "content_block_stop":
                            tb = tool_blocks_by_index.pop(event.index, None)
                            if tb and on_tool_block_complete:
                                try:
                                    parsed = json.loads(tb["input_json"] or "{}")
                                except Exception:
                                    parsed = {}
                                on_tool_block_complete({
                                    "type": "tool_use",
                                    "id": _safe_utf8_text(tb["id"]),
                                    "name": _safe_utf8_text(tb["name"]),
                                    "input": _sanitize_for_utf8(parsed),
                                })
                    final_message = await stream.get_final_message()
            except Exception as exc:
                if self._supports_cache_control and is_cache_control_unsupported_error(exc):
                    self._supports_cache_control = False
                    return await _do()
                raise

            final_message.content = [b for b in final_message.content if b.type != "thinking"]
            return final_message

        return await _with_retry(_do)

    # ─── OpenAI-compatible backend ─────────────────────────────────────

    async def _chat_openai(self, user_message: str) -> None:
        user_message = _safe_utf8_text(user_message)
        self._openai_messages.append({"role": "user", "content": user_message})

        memory_prefetch: MemoryPrefetch | None = None
        if not self.is_sub_agent and self._custom_system_prompt is None:
            sq = self._build_side_query()
            if sq:
                memory_prefetch = start_memory_prefetch(
                    user_message,
                    sq,
                    self._already_surfaced_memories,
                    self._session_memory_bytes,
                )

        turn_idx = 0
        while True:
            if self._aborted:
                break
            turn_idx += 1
            self._run_compression_pipeline()

            if memory_prefetch and memory_prefetch.settled and not memory_prefetch.consumed:
                memory_prefetch.consumed = True
                try:
                    memories = memory_prefetch.task.result()
                    if memories:
                        injection_text = _safe_utf8_text(format_memories_for_injection(memories))
                        last = self._openai_messages[-1] if self._openai_messages else None
                        if last and last.get("role") == "user":
                            last["content"] = (last.get("content") or "") + "\n\n" + injection_text
                        else:
                            self._openai_messages.append({"role": "user", "content": injection_text})
                        for m in memories:
                            self._already_surfaced_memories.add(m.path)
                            self._session_memory_bytes += len(m.content.encode())
                except Exception:
                    pass

            if not self.is_sub_agent:
                start_spinner()

            t_llm = time.perf_counter()
            response = await self._call_openai_stream(
                include_git_delta=(turn_idx > 1 and self._last_tool_name in {"write_file", "edit_file", "run_shell"}),
            )
            llm_ms = round((time.perf_counter() - t_llm) * 1000, 2)

            if not self.is_sub_agent:
                stop_spinner()

            self.last_api_call_time = time.time()
            usage_rec = self.cache_stats.record_openai_usage(response.get("usage"))
            self.total_input_tokens += usage_rec["total_input"]
            self.total_output_tokens += usage_rec["output"]
            self.last_input_token_count = usage_rec["total_input"]
            self._tracer.emit(
                "llm_call",
                backend="openai",
                model=self.model,
                duration_ms=llm_ms,
                total_input_tokens=usage_rec["total_input"],
                cache_read_tokens=usage_rec["cache_read"],
                output_tokens=usage_rec["output"],
            )

            choice = response.get("choices", [{}])[0] if response.get("choices") else {}
            message = choice.get("message", {})
            self._openai_messages.append(message)

            tool_calls = message.get("tool_calls")
            if not tool_calls:
                if not self.is_sub_agent:
                    print_cost(
                        self.total_input_tokens,
                        self.total_output_tokens,
                        cache_read_tokens=self.cache_stats.total_cache_read_tokens,
                    )
                break

            self.current_turns += 1
            budget = self._check_budget()
            if budget["exceeded"]:
                print_info(f"Budget exceeded: {budget['reason']}")
                for tc in tool_calls:
                    if tc.get("id"):
                        self._openai_messages.append({
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": f"Tool execution skipped: {budget['reason']}",
                        })
                break

            # Phase 1: permission check all tool calls in this turn.
            oai_checked: list[dict[str, Any]] = []
            for tc in tool_calls:
                if self._aborted:
                    break
                if tc.get("type") != "function":
                    continue
                fn_name = tc["function"]["name"]
                try:
                    inp = json.loads(tc["function"]["arguments"])
                except Exception:
                    inp = {}

                print_tool_call(fn_name, inp)
                perm = check_permission(
                    fn_name,
                    inp,
                    self.permission_mode,
                    self._plan_file_path,
                    workspace_dir=self.workspace_dir,
                )
                if perm["action"] == "deny":
                    print_info(f"Denied: {perm.get('message', '')}")
                    self._record_tool_outcome(fn_name, False)
                    oai_checked.append({
                        "tc": tc,
                        "fn": fn_name,
                        "inp": inp,
                        "allowed": False,
                        "result": f"Action denied: {perm.get('message', '')}",
                    })
                    continue
                if perm["action"] == "confirm" and perm.get("message") and perm["message"] not in self._confirmed_paths:
                    confirmed = await self._confirm_dangerous(perm["message"])
                    if not confirmed:
                        self._record_tool_outcome(fn_name, False)
                        oai_checked.append({
                            "tc": tc,
                            "fn": fn_name,
                            "inp": inp,
                            "allowed": False,
                            "result": "User denied this action.",
                        })
                        continue
                    self._confirmed_paths.add(perm["message"])
                oai_checked.append({"tc": tc, "fn": fn_name, "inp": inp, "allowed": True})

            # Phase 2: batch consecutive concurrency-safe tools and execute ONCE per tool call.
            oai_batches: list[dict[str, Any]] = []
            for ct in oai_checked:
                safe = ct["allowed"] and ct["fn"] in CONCURRENCY_SAFE_TOOLS
                if safe and oai_batches and oai_batches[-1]["concurrent"]:
                    oai_batches[-1]["items"].append(ct)
                else:
                    oai_batches.append({"concurrent": safe, "items": [ct]})

            oai_context_break = False
            for batch in oai_batches:
                if oai_context_break or self._aborted:
                    break
                if batch["concurrent"]:
                    async def _run_oai_safe(ct_item: dict) -> tuple[dict, str, str]:
                        try:
                            raw_val = await self._execute_tool_call(ct_item["fn"], ct_item["inp"])
                        except Exception as e:
                            raw_val = f"Error executing tool: {e}"
                        raw_val = _safe_utf8_text(raw_val)
                        res_val = self._persist_large_result(ct_item["fn"], raw_val)
                        print_tool_result(ct_item["fn"], res_val)
                        return ct_item, raw_val, res_val

                    results = await asyncio.gather(*[_run_oai_safe(ct) for ct in batch["items"]])
                    for ct_item, raw_val, res_val in results:
                        self._record_tool_outcome(
                            ct_item["fn"],
                            not self._looks_like_tool_failure(ct_item["fn"], raw_val, res_val),
                        )
                        self._openai_messages.append({
                            "role": "tool",
                            "tool_call_id": ct_item["tc"]["id"],
                            "content": res_val,
                        })
                else:
                    for ct in batch["items"]:
                        if not ct["allowed"]:
                            self._openai_messages.append({
                                "role": "tool",
                                "tool_call_id": ct["tc"]["id"],
                                "content": ct["result"],
                            })
                            continue

                        try:
                            raw = await self._execute_tool_call(ct["fn"], ct["inp"])
                        except Exception as e:
                            raw = f"Error executing tool: {e}"
                        raw = _safe_utf8_text(raw)
                        res = self._persist_large_result(ct["fn"], raw)
                        print_tool_result(ct["fn"], res)
                        self._record_tool_outcome(ct["fn"], not self._looks_like_tool_failure(ct["fn"], raw, res))

                        if self._context_cleared:
                            self._context_cleared = False
                            self._openai_messages.append({"role": "user", "content": res})
                            oai_context_break = True
                            break

                        self._openai_messages.append({
                            "role": "tool",
                            "tool_call_id": ct["tc"]["id"],
                            "content": res,
                        })

            self._context_cleared = False
            await self._check_and_compact()

    async def _call_openai_stream(self, *, include_git_delta: bool = False) -> dict:
        async def _do():
            reminder = self._build_outgoing_reminder(include_git_delta=include_git_delta)
            outgoing_msgs = inject_ephemeral_tail_reminder(self._openai_messages, reminder)
            stream = await self._openai_client.chat.completions.create(
                model=self.model,
                tools=_sanitize_for_utf8(_to_openai_tools(self._get_api_tools())),
                messages=_sanitize_for_utf8(outgoing_msgs),
                stream=True,
                stream_options={"include_usage": True},
            )

            content = ""
            first_text = True
            tool_calls: dict[int, dict] = {}
            finish_reason = ""
            usage = None

            async for chunk in stream:
                if getattr(chunk, "usage", None):
                    usage_obj = chunk.usage
                    details = getattr(usage_obj, "prompt_tokens_details", None)
                    usage = {
                        "prompt_tokens": getattr(usage_obj, "prompt_tokens", 0) or 0,
                        "completion_tokens": getattr(usage_obj, "completion_tokens", 0) or 0,
                        "prompt_cache_hit_tokens": getattr(usage_obj, "prompt_cache_hit_tokens", 0) or 0,
                        "prompt_tokens_details": {
                            "cached_tokens": getattr(details, "cached_tokens", 0) or 0
                        } if details is not None else {},
                    }

                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta

                if delta and delta.content:
                    if first_text:
                        stop_spinner()
                        self._emit_text("\n")
                        first_text = False
                    self._emit_text(delta.content)
                    content += _safe_utf8_text(delta.content)

                if delta and delta.tool_calls:
                    for tc in delta.tool_calls:
                        existing = tool_calls.get(tc.index)
                        if existing:
                            if tc.function and tc.function.arguments:
                                existing["arguments"] += _safe_utf8_text(tc.function.arguments)
                        else:
                            tool_calls[tc.index] = {
                                "id": _safe_utf8_text(tc.id or ""),
                                "name": _safe_utf8_text((tc.function.name if tc.function else "") or ""),
                                "arguments": _safe_utf8_text((tc.function.arguments if tc.function else "") or ""),
                            }

                if chunk.choices[0].finish_reason:
                    finish_reason = chunk.choices[0].finish_reason

            assembled = None
            if tool_calls:
                assembled = [
                    {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                    for _, tc in sorted(tool_calls.items())
                ]

            return {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": content or None,
                        "tool_calls": assembled,
                    },
                    "finish_reason": finish_reason or "stop",
                }],
                "usage": usage or {"prompt_tokens": 0, "completion_tokens": 0},
            }

        return await _with_retry(_do)

    async def _confirm_dangerous(self, command: str) -> bool:
        print_confirmation(command)
        if self.confirm_fn:
            return await self.confirm_fn(command)
        try:
            answer = input("  Allow? (y/n): ")
            return answer.lower().startswith("y")
        except EOFError:
            return False
