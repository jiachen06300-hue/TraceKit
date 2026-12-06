"""KV-cache-friendly context budgeting, Anthropic prompt cache breakpoints, and dual-track token estimation."""

from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import dataclass
from typing import Any


_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def estimate_text_tokens(text: object) -> int:
    """Estimate token count for mixed CJK/ASCII text without external tokenizer dependencies."""
    raw = str(text or "")
    if not raw:
        return 0
    cjk_chars = len(_CJK_RE.findall(raw))
    other_chars = len(raw) - cjk_chars
    # CJK characters average ~1.5 chars/token; ASCII/code averages ~3.8 chars/token.
    return max(1, int(cjk_chars / 1.5 + other_chars / 3.8) + 2)


def estimate_messages_tokens(
    messages: list[dict[str, Any]],
    *,
    system_prompt: str = "",
    tools: list[dict[str, Any]] | None = None,
) -> int:
    """Estimate total input tokens for system prompt + tools + message history."""
    total = estimate_text_tokens(system_prompt)
    if tools:
        try:
            total += estimate_text_tokens(json.dumps(tools, ensure_ascii=False))
        except Exception:
            total += len(tools) * 120
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        total += 4  # role / framing overhead
        content = msg.get("content")
        if isinstance(content, str):
            total += estimate_text_tokens(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    btype = block.get("type")
                    if btype == "text":
                        total += estimate_text_tokens(block.get("text"))
                    elif btype == "tool_use":
                        total += estimate_text_tokens(block.get("name"))
                        total += estimate_text_tokens(json.dumps(block.get("input") or {}, ensure_ascii=False))
                    elif btype == "tool_result":
                        total += estimate_text_tokens(block.get("content"))
                    else:
                        total += estimate_text_tokens(json.dumps(block, ensure_ascii=False))
                else:
                    total += estimate_text_tokens(block)
        tool_calls = msg.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                total += estimate_text_tokens(json.dumps(tc, ensure_ascii=False))
    return total


@dataclass
class CacheStats:
    """Tracks prompt cache hit/write telemetry across Anthropic and OpenAI-compatible backends."""

    total_uncached_input_tokens: int = 0
    total_cache_read_tokens: int = 0
    total_cache_creation_tokens: int = 0
    total_output_tokens: int = 0
    api_calls: int = 0
    cache_hits: int = 0
    last_turn_cache_read: int = 0
    last_turn_input_total: int = 0

    @property
    def total_input_tokens(self) -> int:
        return (
            self.total_uncached_input_tokens
            + self.total_cache_read_tokens
            + self.total_cache_creation_tokens
        )

    @property
    def cache_hit_rate(self) -> float:
        denom = self.total_input_tokens
        if denom <= 0:
            return 0.0
        return self.total_cache_read_tokens / denom

    @property
    def last_turn_hit_rate(self) -> float:
        if self.last_turn_input_total <= 0:
            return 0.0
        return self.last_turn_cache_read / self.last_turn_input_total

    def record_anthropic_usage(self, usage: Any) -> dict[str, int]:
        uncached = int(getattr(usage, "input_tokens", 0) or 0)
        cache_read = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
        cache_create = int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        output = int(getattr(usage, "output_tokens", 0) or 0)

        self.total_uncached_input_tokens += uncached
        self.total_cache_read_tokens += cache_read
        self.total_cache_creation_tokens += cache_create
        self.total_output_tokens += output
        self.api_calls += 1
        if cache_read > 0:
            self.cache_hits += 1
        turn_total = uncached + cache_read + cache_create
        self.last_turn_cache_read = cache_read
        self.last_turn_input_total = turn_total
        return {
            "uncached_input": uncached,
            "cache_read": cache_read,
            "cache_creation": cache_create,
            "total_input": turn_total,
            "output": output,
        }

    def record_openai_usage(self, usage: dict[str, Any] | None) -> dict[str, int]:
        usage = usage or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0) or 0)
        completion_tokens = int(usage.get("completion_tokens", 0) or 0)
        details = usage.get("prompt_tokens_details")
        cached = 0
        if isinstance(details, dict):
            cached = int(details.get("cached_tokens", 0) or 0)
        if cached <= 0:
            cached = int(usage.get("prompt_cache_hit_tokens", 0) or 0)
        cached = min(cached, prompt_tokens)
        uncached = max(0, prompt_tokens - cached)

        self.total_uncached_input_tokens += uncached
        self.total_cache_read_tokens += cached
        self.total_output_tokens += completion_tokens
        self.api_calls += 1
        if cached > 0:
            self.cache_hits += 1
        self.last_turn_cache_read = cached
        self.last_turn_input_total = prompt_tokens
        return {
            "uncached_input": uncached,
            "cache_read": cached,
            "cache_creation": 0,
            "total_input": prompt_tokens,
            "output": completion_tokens,
        }

    def estimated_cost_usd(self) -> float:
        """Estimate USD cost accounting for 90% input discount on cache hits and 1.25x on cache writes."""
        in_cost = (
            (self.total_uncached_input_tokens / 1_000_000) * 3.0
            + (self.total_cache_creation_tokens / 1_000_000) * 3.75
            + (self.total_cache_read_tokens / 1_000_000) * 0.30
        )
        out_cost = (self.total_output_tokens / 1_000_000) * 15.0
        return in_cost + out_cost

    def to_dict(self) -> dict[str, Any]:
        return {
            "input": self.total_input_tokens,
            "uncached_input": self.total_uncached_input_tokens,
            "cache_read": self.total_cache_read_tokens,
            "cache_creation": self.total_cache_creation_tokens,
            "output": self.total_output_tokens,
            "api_calls": self.api_calls,
            "cache_hits": self.cache_hits,
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "last_turn_hit_rate": round(self.last_turn_hit_rate, 4),
            "estimated_cost_usd": round(self.estimated_cost_usd(), 6),
        }


def prompt_caching_enabled() -> bool:
    raw = os.environ.get("BEAR_PROMPT_CACHE", "1").strip().lower()
    return raw not in {"0", "false", "no", "off"}


def is_cache_control_unsupported_error(error: Exception) -> bool:
    status = getattr(error, "status_code", None) or getattr(error, "status", None)
    if status not in (400, 422):
        return False
    msg = str(error).lower()
    return "cache_control" in msg or "ephemeral" in msg or "extra_forbidden" in msg


def apply_anthropic_cache_breakpoints(
    *,
    system_prompt: str,
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    enable_cache: bool = True,
) -> tuple[str | list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Attach Anthropic ephemeral cache_control breakpoints without mutating stored messages."""
    if not enable_cache or not prompt_caching_enabled():
        return system_prompt, tools, messages

    system_payload: str | list[dict[str, Any]] = system_prompt
    if system_prompt:
        system_payload = [
            {
                "type": "text",
                "text": system_prompt,
                "cache_control": {"type": "ephemeral"},
            }
        ]

    tools_payload = copy.deepcopy(tools)
    if tools_payload:
        tools_payload[-1]["cache_control"] = {"type": "ephemeral"}

    messages_payload = copy.deepcopy(messages)
    # Mark the penultimate user message so the entire prior conversation prefix is cached.
    user_indices = [i for i, m in enumerate(messages_payload) if isinstance(m, dict) and m.get("role") == "user"]
    if len(user_indices) >= 2:
        target_idx = user_indices[-2]
        target_msg = messages_payload[target_idx]
        content = target_msg.get("content")
        if isinstance(content, str) and content:
            target_msg["content"] = [
                {"type": "text", "text": content, "cache_control": {"type": "ephemeral"}}
            ]
        elif isinstance(content, list) and content:
            last_block = content[-1]
            if isinstance(last_block, dict):
                last_block["cache_control"] = {"type": "ephemeral"}

    return system_payload, tools_payload, messages_payload


def build_runtime_delta_reminder(
    *,
    utilization: float,
    tool_error_streak: int,
    same_tool_repeat_count: int,
    fold_count: int,
    permission_mode: str,
    plan_file_path: str | None = None,
    git_status_summary: str = "",
) -> str:
    """Build an ephemeral tail <system-reminder> for dynamic per-turn signals.

    Keeping these dynamic signals at the tail rather than inside the system prompt
    keeps the prompt prefix byte-identical across turns and preserves KV cache hits.
    """
    notes: list[str] = []
    if utilization >= 0.55:
        notes.append(f"Context utilization is high ({utilization:.0%}). Call `compact_context` if more multi-step exploration is needed.")
    if tool_error_streak >= 2:
        notes.append(f"Tool error streak={tool_error_streak}. Diagnose root cause or call `compact_context` to reset strategy instead of retrying blindly.")
    if same_tool_repeat_count >= 4:
        notes.append(f"Same tool called {same_tool_repeat_count} times consecutively. Verify progress or switch approach.")
    if permission_mode == "plan" and plan_file_path:
        notes.append(f"Plan Mode active: read-only except `{plan_file_path}`. Call `exit_plan_mode` when ready.")
    if git_status_summary:
        notes.append(f"Workspace changes:\n{git_status_summary}")
    if fold_count > 0 and utilization < 0.20:
        notes.append(f"Resuming after context fold #{fold_count}. Verify referenced files/symbols before editing.")

    if not notes:
        return ""
    body = "\n".join(f"- {line}" for line in notes)
    return f"<system-reminder>\n[Runtime State]\n{body}\n</system-reminder>"


def inject_ephemeral_tail_reminder(
    messages: list[dict[str, Any]],
    reminder: str,
) -> list[dict[str, Any]]:
    """Return a shallow-copied payload with `reminder` appended ONLY to the outgoing tail turn."""
    if not reminder.strip() or not messages:
        return messages
    cloned = list(messages)
    last = dict(cloned[-1])
    content = last.get("content")
    if isinstance(content, str):
        last["content"] = f"{content}\n\n{reminder}" if content else reminder
    elif isinstance(content, list):
        new_blocks = list(content)
        new_blocks.append({"type": "text", "text": reminder})
        last["content"] = new_blocks
    else:
        cloned.append({"role": "user", "content": reminder})
        return cloned
    cloned[-1] = last
    return cloned
