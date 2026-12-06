#!/usr/bin/env python3
from __future__ import annotations

import fnmatch
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from agents.memory import get_memory_dir
from agents.sandbox import (
    SandboxRunner,
    WorkspaceCheckpointManager,
    inspect_command_safety,
)

IS_WIN = sys.platform == "win32"

ToolDef = dict  # Anthropic tool schema dict
PermissionMode = str  # "default" | "plan" | "acceptEdits" | "bypassPermissions" | "dontAsk"

READ_TOOLS = {
    "read_file",
    "list_files",
    "grep_search",
    "compact_context",
    "tool_search",
}
EDIT_TOOLS = {"write_file", "edit_file", "skill_evolve", "skill_create", "rollback_checkpoint"}

# Concurrency-safe read-only tools that can execute in parallel.
CONCURRENCY_SAFE_TOOLS = {"read_file", "list_files", "grep_search", "tool_search"}


class ToolRegistry:
    """Session-scoped tool registry that keeps top-level API tool schemas static for KV cache stability."""

    def __init__(self, base_tools: list[ToolDef] | None = None):
        self._base_tools: list[ToolDef] = list(base_tools if base_tools is not None else tool_definitions)
        self._deferred_tools: dict[str, ToolDef] = {}
        for t in self._base_tools:
            if t.get("deferred"):
                self._deferred_tools[t["name"]] = dict(t)

    def register_deferred_tools(self, extra_tools: list[ToolDef]) -> None:
        for t in extra_tools:
            self._deferred_tools[t["name"]] = dict(t)

    def get_static_api_tools(self) -> list[ToolDef]:
        """Return a byte-stable list of top-level tool schemas (excluding deferred tools)."""
        return [
            {k: v for k, v in t.items() if k != "deferred"}
            for t in self._base_tools
            if not t.get("deferred")
        ]

    def get_deferred_names(self) -> list[str]:
        return sorted(self._deferred_tools.keys())

    def search_deferred(self, query: str) -> list[ToolDef]:
        q = (query or "").lower()
        return [
            t
            for t in self._deferred_tools.values()
            if not q or q in t["name"].lower() or q in (t.get("description") or "").lower()
        ]

    def get_deferred_tool(self, name: str) -> ToolDef | None:
        return self._deferred_tools.get(name)


_activated_tools: set[str] = set()


def reset_activated_tools() -> None:
    _activated_tools.clear()


def get_active_tool_definitions(all_tools: list[ToolDef] | None = None) -> list[ToolDef]:
    """Return active top-level tool definitions, excluding deferred schemas so API prefix stays static."""
    tools = all_tools if all_tools is not None else tool_definitions
    return [
        {k: v for k, v in t.items() if k != "deferred"}
        for t in tools
        if not t.get("deferred") or t["name"] in _activated_tools
    ]


def get_deferred_tool_names(all_tools: list[ToolDef] | None = None) -> list[str]:
    tools = all_tools if all_tools is not None else tool_definitions
    return [t["name"] for t in tools if t.get("deferred") and t["name"] not in _activated_tools]


# Built-in tool definitions
tool_definitions: list[ToolDef] = [
    {
        "name": "read_file",
        "description": "Read the contents of a file. Returns the file content with line numbers.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "The path to the file to read"},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "write_file",
        "description": "Write content to a file. Creates the file if it doesn't exist, overwrites if it does.",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "The path to the file to write"},
                "content": {"type": "string", "description": "The content to write to the file"},
            },
            "required": ["file_path", "content"],
        },
    },
    {
        "name": "edit_file",
        "description": "Edit a file by replacing an exact string match with new content. The old_string must match exactly (including whitespace and indentation).",
        "input_schema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "The path to the file to edit"},
                "old_string": {"type": "string", "description": "The exact string to find and replace"},
                "new_string": {"type": "string", "description": "The string to replace it with"},
            },
            "required": ["file_path", "old_string", "new_string"],
        },
    },
    {
        "name": "list_files",
        "description": "List files matching a glob pattern. Returns matching file paths.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": 'Glob pattern to match files (e.g., "**/*.py", "src/**/*")'},
                "path": {"type": "string", "description": "Base directory to search from. Defaults to current workspace."},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "grep_search",
        "description": "Search for a pattern in files. Returns matching lines with file paths and line numbers.",
        "input_schema": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "The regex pattern to search for"},
                "path": {"type": "string", "description": "Directory or file to search in. Defaults to current workspace."},
                "include": {"type": "string", "description": 'File glob pattern to include (e.g., "*.ts", "*.py")'},
            },
            "required": ["pattern"],
        },
    },
    {
        "name": "run_shell",
        "description": "Execute a shell command inside the sandboxed workspace and return its output. Use this for running tests, installing packages, git operations, etc.",
        "input_schema": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "The shell command to execute"},
                "timeout": {"type": "number", "description": "Timeout in milliseconds (default: 30000)"},
            },
            "required": ["command"],
        },
    },
    {
        "name": "run_python_sandbox",
        "description": "Execute a Python snippet inside the workspace sandbox with secrets scrubbed from environment. Ideal for programmatic multi-file inspection, AST analysis, or filtering large datasets before returning a concise summary.",
        "input_schema": {
            "type": "object",
            "properties": {
                "code": {"type": "string", "description": "Python code to run in the workspace sandbox"},
                "timeout_s": {"type": "number", "description": "Timeout in seconds (default: 15)"},
            },
            "required": ["code"],
        },
    },
    {
        "name": "rollback_checkpoint",
        "description": "List available transactional workspace checkpoints or roll back files to a previous checkpoint.",
        "input_schema": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["list", "rollback"],
                    "description": "Whether to list checkpoints or roll back to one. Defaults to list.",
                },
                "checkpoint_id": {
                    "type": "string",
                    "description": "Optional checkpoint_id to roll back to (defaults to latest).",
                },
            },
        },
    },
    {
        "name": "skill",
        "description": "Invoke a registered skill by name. Skills are prompt templates loaded from .bear/skills/. Returns the skill's resolved prompt to follow.",
        "input_schema": {
            "type": "object",
            "properties": {
                "skill_name": {"type": "string", "description": "The name of the skill to invoke"},
                "args": {"type": "string", "description": "Optional arguments to pass to the skill"},
            },
            "required": ["skill_name"],
        },
    },
    {
        "name": "compact_context",
        "description": "Compact the current conversation context into structured session memory when the context is long, tool results are noisy, or a strategy reset is useful. This preserves task progress, current next steps, evidence ledger, and tool-use experience.",
        "input_schema": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "Brief reason for compacting now, such as long context, many tool calls, repeated failures, or strategy change.",
                },
            },
        },
    },
    {
        "name": "skill_evolve",
        "description": "Persist an explicit reusable user correction or workflow preference into an existing skill. Creates a version snapshot before editing the skill.",
        "input_schema": {
            "type": "object",
            "properties": {
                "skill_name": {"type": "string", "description": "The registered skill name to evolve"},
                "lesson": {"type": "string", "description": "Durable reusable rule to add to the skill"},
                "rationale": {"type": "string", "description": "Why this lesson should affect future similar tasks"},
                "target": {
                    "type": "string",
                    "enum": ["active", "project", "user"],
                    "description": "Which skill file to update. Defaults to active.",
                },
            },
            "required": ["skill_name", "lesson"],
        },
    },
    {
        "name": "skill_create",
        "description": "Create a new reusable skill from explicit durable workflow guidance when no suitable existing skill exists.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Concise reusable skill name"},
                "description": {"type": "string", "description": "One-sentence description of what the skill does and when to use it"},
                "instructions": {"type": "string", "description": "Reusable SKILL.md body. Focus on durable method, constraints, and workflow, not one-off task content."},
                "when_to_use": {"type": "string", "description": "Trigger condition for auto-invocation"},
                "target": {
                    "type": "string",
                    "enum": ["project", "user"],
                    "description": "Where to create the skill. Defaults to project.",
                },
                "context": {
                    "type": "string",
                    "enum": ["inline", "fork"],
                    "description": "Skill execution mode. Defaults to inline.",
                },
                "user_invocable": {"type": "boolean", "description": "Whether users can invoke it manually with /<skill>. Defaults to false."},
                "allowed_tools": {"type": "string", "description": "Optional comma-separated allowed tools for fork mode"},
                "evidence": {"type": "string", "description": "Short user-provided evidence showing why this is reusable"},
            },
            "required": ["name", "description", "instructions"],
        },
    },
    {
        "name": "enter_plan_mode",
        "description": "Enter plan mode to switch to a read-only planning phase. In plan mode, you can only read files and write to the plan file.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "exit_plan_mode",
        "description": "Exit plan mode after you have finished writing your plan to the plan file.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "agent",
        "description": "Launch a sub-agent to handle a task autonomously. Sub-agents have isolated context and optional git worktree isolation. Types: 'explore' (read-only), 'plan' (read-only), 'verifier' (read + test execution), 'general' (full tools).",
        "input_schema": {
            "type": "object",
            "properties": {
                "description": {"type": "string", "description": "Short (3-5 word) description of the sub-agent's task"},
                "prompt": {"type": "string", "description": "Detailed task instructions for the sub-agent"},
                "type": {"type": "string", "enum": ["explore", "plan", "verifier", "general"], "description": "Agent type. Default: general"},
                "isolation": {"type": "string", "enum": ["shared", "worktree"], "description": "Use 'worktree' for isolated git branch mutations."},
                "apply_changes": {"type": "boolean", "description": "When isolation='worktree', apply verified patch back to main workspace if clean."},
            },
            "required": ["description", "prompt"],
        },
    },
    {
        "name": "batch_agents",
        "description": "Run multiple sub-agents in parallel (optionally each in its own isolated git worktree) and return structured summaries + diffs.",
        "input_schema": {
            "type": "object",
            "properties": {
                "tasks": {
                    "type": "array",
                    "description": "List of independent sub-agent tasks to run concurrently",
                    "items": {
                        "type": "object",
                        "properties": {
                            "description": {"type": "string"},
                            "prompt": {"type": "string"},
                            "type": {"type": "string", "enum": ["explore", "plan", "verifier", "general"]},
                            "isolation": {"type": "string", "enum": ["shared", "worktree"]},
                        },
                        "required": ["description", "prompt"],
                    },
                },
            },
            "required": ["tasks"],
        },
    },
    {
        "name": "tool_search",
        "description": "Search deferred or MCP tools by keyword without mutating top-level tool schemas (keeps prompt KV cache intact). Use call_deferred_tool to invoke matched tools.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Tool name or search keywords"},
            },
            "required": ["query"],
        },
    },
    {
        "name": "call_deferred_tool",
        "description": "Invoke a deferred or dynamically discovered MCP tool by name with JSON arguments.",
        "input_schema": {
            "type": "object",
            "properties": {
                "tool_name": {"type": "string", "description": "Exact name of the deferred or MCP tool"},
                "arguments": {"type": "object", "description": "Arguments dictionary matching the tool's input_schema"},
            },
            "required": ["tool_name"],
        },
    },
]


# ─── Path resolution & file/search operations ─────────────────────────


def _resolve_tool_path(
    raw_path: str,
    *,
    must_exist: bool = True,
    workspace_dir: Path | None = None,
) -> Path:
    base = (workspace_dir or Path.cwd()).resolve()
    path = Path(raw_path)
    if not path.is_absolute():
        return (base / path).resolve()
    if path.exists():
        return path

    parts = path.parts
    for i in range(1, len(parts)):
        candidate = base.joinpath(*parts[i:])
        if must_exist and candidate.exists():
            return candidate
        if not must_exist and candidate.parent.exists():
            return candidate
    return path


def _read_file(inp: dict, *, workspace_dir: Path | None = None) -> str:
    try:
        path = _resolve_tool_path(inp["file_path"], workspace_dir=workspace_dir)
        content = path.read_text(errors="replace")
        lines = content.split("\n")
        numbered = "\n".join(f"{i + 1:4d} | {line}" for i, line in enumerate(lines))
        return numbered
    except Exception as e:
        return f"Error reading file: {e}"


def _write_file(inp: dict, *, workspace_dir: Path | None = None) -> str:
    try:
        path = _resolve_tool_path(inp["file_path"], must_exist=False, workspace_dir=workspace_dir)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(inp["content"])
        _auto_update_memory_index(str(path))
        lines = inp["content"].split("\n")
        line_count = len(lines)
        preview = "\n".join(f"{i + 1:4d} | {l}" for i, l in enumerate(lines[:30]))
        trunc = f"\n  ... ({line_count} lines total)" if line_count > 30 else ""
        return f"Successfully wrote to {inp['file_path']} ({line_count} lines)\n\n{preview}{trunc}"
    except Exception as e:
        return f"Error writing file: {e}"


def _auto_update_memory_index(file_path: str) -> None:
    try:
        mem_dir = str(get_memory_dir())
        if file_path.startswith(mem_dir) and file_path.endswith(".md") and not file_path.endswith("MEMORY.md"):
            mem_path = Path(mem_dir)
            lines = ["# Memory Index", ""]
            for f in sorted(mem_path.glob("*.md")):
                if f.name == "MEMORY.md":
                    continue
                try:
                    raw = f.read_text()
                    name_match = re.search(r"^name:\s*(.+)$", raw, re.MULTILINE)
                    type_match = re.search(r"^type:\s*(.+)$", raw, re.MULTILINE)
                    desc_match = re.search(r"^description:\s*(.+)$", raw, re.MULTILINE)
                    if name_match and type_match:
                        n = name_match.group(1).strip()
                        t = type_match.group(1).strip()
                        d = desc_match.group(1).strip() if desc_match else ""
                        lines.append(f"- **[{n}]({f.name})** ({t}) — {d}")
                except Exception:
                    pass
            (mem_path / "MEMORY.md").write_text("\n".join(lines))
    except Exception:
        pass


def _normalize_quotes(s: str) -> str:
    s = re.sub("[\u2018\u2019\u2032]", "'", s)
    s = re.sub('[\u201c\u201d\u2033]', '"', s)
    return s


def _find_actual_string(file_content: str, search_string: str) -> str | None:
    if search_string in file_content:
        return search_string
    norm_search = _normalize_quotes(search_string)
    norm_file = _normalize_quotes(file_content)
    idx = norm_file.find(norm_search)
    if idx != -1:
        return file_content[idx : idx + len(search_string)]
    return None


def _generate_diff(old_content: str, old_string: str, new_string: str) -> str:
    before_change = old_content.split(old_string)[0]
    line_num = before_change.count("\n") + 1
    old_lines = old_string.split("\n")
    new_lines = new_string.split("\n")

    parts = [f"@@ -{line_num},{len(old_lines)} +{line_num},{len(new_lines)} @@"]
    for l in old_lines:
        parts.append(f"- {l}")
    for l in new_lines:
        parts.append(f"+ {l}")
    return "\n".join(parts)


def _edit_file(inp: dict, *, workspace_dir: Path | None = None) -> str:
    try:
        path = _resolve_tool_path(inp["file_path"], workspace_dir=workspace_dir)
        content = path.read_text(errors="replace")

        actual = _find_actual_string(content, inp["old_string"])
        if not actual:
            return f"Error: old_string not found in {inp['file_path']}"

        occurrences = content.count(actual)
        if occurrences > 1:
            return f"Error: old_string found {occurrences} times in {inp['file_path']}. Must be unique."

        new_content = content.replace(actual, inp["new_string"], 1)
        path.write_text(new_content)

        diff = _generate_diff(content, actual, inp["new_string"])
        quote_note = " (matched via quote normalization)" if actual != inp["old_string"] else ""
        return f"Successfully edited {inp['file_path']}{quote_note}\n\n{diff}"
    except Exception as e:
        return f"Error editing file: {e}"


def _list_files(inp: dict, *, workspace_dir: Path | None = None) -> str:
    try:
        base_dir = (workspace_dir or Path.cwd()).resolve()
        raw_base = inp.get("path") or "."
        base = _resolve_tool_path(raw_base, workspace_dir=base_dir)
        pattern = inp["pattern"]
        files: list[str] = []
        for p in base.glob(pattern):
            if p.is_file():
                rel = str(p.relative_to(base))
                parts = rel.split(os.sep)
                if "node_modules" in parts or ".git" in parts:
                    continue
                files.append(rel)
                if len(files) >= 200:
                    break
        if not files:
            return "No files found matching the pattern."
        result = "\n".join(files[:200])
        if len(files) > 200:
            result += f"\n...and {len(files) - 200} more files are found ..."
        return result
    except Exception as e:
        return f"Error listing files: {e}"


def _grep_search(inp: dict, *, workspace_dir: Path | None = None) -> str:
    pattern = inp["pattern"]
    base_dir = (workspace_dir or Path.cwd()).resolve()
    path = str(_resolve_tool_path(inp.get("path") or ".", workspace_dir=base_dir))
    include = inp.get("include")

    if not IS_WIN:
        try:
            args = ["grep", "--line-number", "--color=never", "-r"]
            if include:
                args.append(f"--include={include}")
            args.extend(["--", pattern, path])

            result = subprocess.run(
                args, capture_output=True, text=True, timeout=10
            )
            if result.returncode == 1:
                return "No matches found."
            if result.returncode == 0:
                lines = [l for l in result.stdout.split("\n") if l]
                output = "\n".join(lines[:100])
                if len(lines) > 100:
                    output += f"\n... and {len(lines) - 100} more matches"
                return output
        except Exception:
            pass

    return _grep_python(pattern, path, include)


def _grep_python(pattern: str, directory: str, include: str | None) -> str:
    regex = re.compile(pattern)
    include_pattern = include
    matches: list[str] = []

    def walk(d: str) -> None:
        if len(matches) >= 200:
            return
        try:
            entries = os.listdir(d)
        except Exception:
            return
        for name in entries:
            if name.startswith(".") or name == "node_modules":
                continue
            full = os.path.join(d, name)
            if os.path.isdir(full):
                walk(full)
                continue
            if include_pattern and not fnmatch.fnmatch(name, include_pattern):
                continue
            try:
                text = Path(full).read_text(errors="replace")
                for i, line in enumerate(text.split("\n")):
                    if regex.search(line):
                        matches.append(f"{full}:{i+1}:{line}")
                        if len(matches) >= 200:
                            return
            except Exception:
                pass

    walk(directory)
    if not matches:
        return "No matches found."
    output = "\n".join(matches[:100])
    if len(matches) > 100:
        output += f"\n... and {len(matches) - 100} more matches"
    return output


MAX_RESULT_CHARS = 50000


def _truncate_result(result: str) -> str:
    if len(result) <= MAX_RESULT_CHARS:
        return result
    keep_each = (MAX_RESULT_CHARS - 60) // 2
    return (
        result[:keep_each]
        + f"\n\n[... truncated {len(result) - keep_each * 2} chars ...]\n\n"
        + result[-keep_each:]
    )


def _run_shell(
    inp: dict,
    *,
    workspace_dir: Path | None = None,
    sandbox_runner: SandboxRunner | None = None,
) -> str:
    runner = sandbox_runner or SandboxRunner(workspace_dir=workspace_dir)
    res = runner.run_shell(
        inp["command"],
        timeout_ms=inp.get("timeout", 30000),
        cwd=workspace_dir,
    )
    if res.get("timed_out"):
        return res.get("stderr") or f"Command timed out after {inp.get('timeout', 30000)}ms"
    if not res.get("ok"):
        stderr = f"\nStderr: {res['stderr']}" if res.get("stderr") else ""
        stdout = f"\nStdout: {res['stdout']}" if res.get("stdout") else ""
        return f"Command failed (exit code {res.get('returncode')}){stdout}{stderr}"
    return res.get("stdout") or "(no output)"


def _run_python_sandbox(
    inp: dict,
    *,
    workspace_dir: Path | None = None,
    sandbox_runner: SandboxRunner | None = None,
) -> str:
    runner = sandbox_runner or SandboxRunner(workspace_dir=workspace_dir)
    res = runner.run_python(
        str(inp.get("code") or ""),
        timeout_s=float(inp.get("timeout_s") or 15.0),
        cwd=workspace_dir,
    )
    if not res.get("ok"):
        stderr = f"\nStderr: {res['stderr']}" if res.get("stderr") else ""
        stdout = f"\nStdout: {res['stdout']}" if res.get("stdout") else ""
        return f"Python sandbox failed (exit code {res.get('returncode')}){stdout}{stderr}"
    return res.get("stdout") or "(no output)"


def is_dangerous(command: str) -> bool:
    return bool(inspect_command_safety(command)["dangerous"])


# ─── Permission rules ──────────────────────────────────────────────────


def _parse_rule(rule: str) -> dict:
    m = re.match(r"^([a-z_]+)\((.+)\)$", rule)
    if m:
        return {"tool": m.group(1), "pattern": m.group(2)}
    return {"tool": rule, "pattern": None}


def _load_settings(file_path: Path) -> dict | None:
    if not file_path.exists():
        return None
    try:
        return json.loads(file_path.read_text())
    except Exception:
        return None


_cached_rules: dict | None = None


def load_permission_rules() -> dict:
    global _cached_rules
    if _cached_rules is not None:
        return _cached_rules

    allow: list[dict] = []
    deny: list[dict] = []

    user_settings = _load_settings(Path.home() / ".bear" / "settings.json")
    project_settings = _load_settings(Path.cwd() / ".bear" / "settings.json")

    for settings in [user_settings, project_settings]:
        if not settings or "permissions" not in settings:
            continue
        perms = settings["permissions"]
        for r in perms.get("allow", []):
            allow.append(_parse_rule(r))
        for r in perms.get("deny", []):
            deny.append(_parse_rule(r))

    _cached_rules = {"allow": allow, "deny": deny}
    return _cached_rules


def _matches_rule(rule: dict, tool_name: str, inp: dict) -> bool:
    if rule["tool"] != tool_name:
        return False
    if rule["pattern"] is None:
        return True

    value = ""
    if tool_name == "run_shell":
        value = inp.get("command", "")
    elif "file_path" in inp:
        value = inp["file_path"]
    else:
        return True

    pattern = rule["pattern"]
    if pattern.endswith("*"):
        return value.startswith(pattern[:-1])
    return value == pattern


def _check_permission_rules(tool_name: str, inp: dict) -> str | None:
    rules = load_permission_rules()
    for rule in rules["deny"]:
        if _matches_rule(rule, tool_name, inp):
            return "deny"
    for rule in rules["allow"]:
        if _matches_rule(rule, tool_name, inp):
            return "allow"
    return None


def check_permission(
    tool_name: str,
    inp: dict,
    mode: str = "default",
    plan_file_path: str | None = None,
    *,
    workspace_dir: Path | None = None,
) -> dict:
    """Returns {"action": "allow"|"deny"|"confirm", "message": ...}"""
    if mode == "bypassPermissions":
        return {"action": "allow"}

    rule_result = _check_permission_rules(tool_name, inp)
    if rule_result == "deny":
        return {"action": "deny", "message": f"Denied by permission rule for {tool_name}"}
    if rule_result == "allow":
        return {"action": "allow"}

    if tool_name in READ_TOOLS:
        return {"action": "allow"}

    if mode == "plan":
        if tool_name in EDIT_TOOLS:
            file_path = inp.get("file_path") or inp.get("path")
            if plan_file_path and file_path == plan_file_path:
                return {"action": "allow"}
            return {"action": "deny", "message": f"Blocked in plan mode: {tool_name}"}
        if tool_name in ("run_shell", "run_python_sandbox"):
            return {"action": "deny", "message": f"{tool_name} blocked in plan mode"}

    if tool_name in ("enter_plan_mode", "exit_plan_mode"):
        return {"action": "allow"}

    if mode == "acceptEdits" and tool_name in EDIT_TOOLS:
        return {"action": "allow"}

    needs_confirm = False
    confirm_message = ""

    if tool_name == "run_shell":
        safety = inspect_command_safety(inp.get("command", ""))
        if safety["dangerous"]:
            needs_confirm = True
            reasons = ", ".join(safety["reasons"][:3])
            confirm_message = f"{inp.get('command', '')} [{reasons}]"
    elif tool_name == "run_python_sandbox":
        code = str(inp.get("code") or "")
        if re.search(r"\b(os\.remove|os\.unlink|shutil\.rmtree|subprocess)\b", code):
            needs_confirm = True
            confirm_message = "python sandbox contains filesystem/subprocess mutation"
    elif tool_name == "write_file" and not _resolve_tool_path(
        inp.get("file_path", ""), must_exist=False, workspace_dir=workspace_dir
    ).exists():
        needs_confirm = True
        confirm_message = f"write new file: {inp.get('file_path', '')}"
    elif tool_name == "edit_file" and not _resolve_tool_path(
        inp.get("file_path", ""), workspace_dir=workspace_dir
    ).exists():
        needs_confirm = True
        confirm_message = f"edit non-existent file: {inp.get('file_path', '')}"
    elif tool_name == "skill_evolve":
        needs_confirm = True
        confirm_message = f"evolve skill: {inp.get('skill_name', '')}"
    elif tool_name == "skill_create":
        needs_confirm = True
        confirm_message = f"create skill: {inp.get('name', '')}"
    elif tool_name == "rollback_checkpoint" and (inp.get("action") or "list") == "rollback":
        needs_confirm = True
        confirm_message = f"rollback workspace to checkpoint: {inp.get('checkpoint_id') or 'latest'}"

    if needs_confirm:
        if mode == "dontAsk":
            return {"action": "deny", "message": f"Auto-denied (dontAsk mode): {confirm_message}"}
        return {"action": "confirm", "message": confirm_message}

    return {"action": "allow"}


# ─── Tool execution entrypoint ─────────────────────────────────────────


async def execute_tool(
    name: str,
    inp: dict,
    read_file_state: dict[str, float] | None = None,
    *,
    workspace_dir: Path | None = None,
    sandbox_runner: SandboxRunner | None = None,
    checkpoint_manager: WorkspaceCheckpointManager | None = None,
    tool_registry: ToolRegistry | None = None,
) -> str:
    if name == "read_file":
        result = _read_file(inp, workspace_dir=workspace_dir)
        if read_file_state is not None and not result.startswith("Error"):
            abs_path = str(_resolve_tool_path(inp["file_path"], workspace_dir=workspace_dir).resolve())
            try:
                read_file_state[abs_path] = os.path.getmtime(abs_path)
            except OSError:
                pass
        return _truncate_result(result)

    if name in ("write_file", "edit_file") and read_file_state is not None:
        abs_path = str(
            _resolve_tool_path(inp["file_path"], must_exist=(name == "edit_file"), workspace_dir=workspace_dir).resolve()
        )
        if os.path.exists(abs_path):
            if abs_path not in read_file_state:
                verb = "writing" if name == "write_file" else "editing"
                return f"Error: You must read this file before {verb}. Use read_file first to see its current contents."
            if os.path.getmtime(abs_path) != read_file_state[abs_path]:
                verb = "writing" if name == "write_file" else "editing"
                return f"Warning: {inp['file_path']} was modified externally since your last read. Please read_file again before {verb}."

    if name == "tool_search":
        query = (inp.get("query") or "").lower()
        if tool_registry is not None:
            matches = tool_registry.search_deferred(query)
        else:
            deferred = [t for t in tool_definitions if t.get("deferred")]
            matches = [
                t
                for t in deferred
                if query in t["name"].lower() or query in (t.get("description") or "").lower()
            ]
        if not matches:
            return "No matching deferred tools found."

        return json.dumps(
            [{"name": t["name"], "description": t.get("description", ""), "input_schema": t["input_schema"]} for t in matches],
            indent=2,
            ensure_ascii=False,
        )

    if name == "rollback_checkpoint":
        if checkpoint_manager is None:
            return json.dumps({"ok": False, "error": "Checkpoint manager is not initialized."})
        action = str(inp.get("action") or "list").strip().lower()
        if action == "rollback":
            res = checkpoint_manager.rollback_to(inp.get("checkpoint_id") or None)
            if res.get("ok") and read_file_state is not None:
                # Invalidate read mtime cache after rollback so agent re-reads modified files safely.
                read_file_state.clear()
            return json.dumps(res, ensure_ascii=False, indent=2)
        return json.dumps(
            {"ok": True, "checkpoints": checkpoint_manager.list_checkpoints()},
            ensure_ascii=False,
            indent=2,
        )

    if name == "skill_evolve":
        from .skills import evolve_skill

        result = evolve_skill(
            skill_name=inp.get("skill_name", ""),
            lesson=inp.get("lesson", ""),
            rationale=inp.get("rationale", ""),
            target=inp.get("target", "active"),
        )
        return _truncate_result(json.dumps(result, ensure_ascii=False, indent=2))

    if name == "skill_create":
        from .skills import create_skill

        result = create_skill(
            name=inp.get("name", ""),
            description=inp.get("description", ""),
            instructions=inp.get("instructions", ""),
            when_to_use=inp.get("when_to_use", "") or inp.get("when-to-use", ""),
            target=inp.get("target", "project"),
            context=inp.get("context", "inline"),
            user_invocable=bool(inp.get("user_invocable", False)),
            allowed_tools=inp.get("allowed_tools"),
            evidence=inp.get("evidence", ""),
        )
        return _truncate_result(json.dumps(result, ensure_ascii=False, indent=2))

    # Create pre-mutation checkpoint for file edits / writes / shell commands.
    if checkpoint_manager is not None:
        if name in ("write_file", "edit_file") and inp.get("file_path"):
            target = _resolve_tool_path(inp["file_path"], must_exist=False, workspace_dir=workspace_dir)
            checkpoint_manager.create_file_checkpoint(f"{name}:{inp['file_path']}", [target])
        elif name == "run_shell":
            checkpoint_manager.create_workspace_checkpoint(f"run_shell:{str(inp.get('command') or '')[:60]}")

    if name == "write_file":
        result = _truncate_result(_write_file(inp, workspace_dir=workspace_dir))
    elif name == "edit_file":
        result = _truncate_result(_edit_file(inp, workspace_dir=workspace_dir))
    elif name == "list_files":
        result = _truncate_result(_list_files(inp, workspace_dir=workspace_dir))
    elif name == "grep_search":
        result = _truncate_result(_grep_search(inp, workspace_dir=workspace_dir))
    elif name == "run_shell":
        result = _truncate_result(_run_shell(inp, workspace_dir=workspace_dir, sandbox_runner=sandbox_runner))
    elif name == "run_python_sandbox":
        result = _truncate_result(_run_python_sandbox(inp, workspace_dir=workspace_dir, sandbox_runner=sandbox_runner))
    else:
        return f"Unknown tool: {name}"

    if name in ("write_file", "edit_file") and read_file_state is not None and not result.startswith("Error"):
        abs_path = str(_resolve_tool_path(inp["file_path"], must_exist=False, workspace_dir=workspace_dir).resolve())
        try:
            read_file_state[abs_path] = os.path.getmtime(abs_path)
        except OSError:
            pass

    return result


def reset_permission_cache() -> None:
    global _cached_rules
    _cached_rules = None
