"""子代理系统 —— 内置代理类型 + 自定义代理类型的 fork-return 与结构化 handoff 模式。
支持 explore（只读）、plan（只读规划）、verifier（测试与校验）、general（全量工具），
另外支持通过 .bear/agents/*.md 定义用户自定义代理。"""

from __future__ import annotations

from pathlib import Path

from .frontmatter import parse_frontmatter
from .tools import tool_definitions, ToolDef

# ─── Read-only / Verifier tool sets ─────────────────────────

READ_ONLY_TOOLS = {"read_file", "list_files", "grep_search"}
VERIFIER_TOOLS = READ_ONLY_TOOLS | {"run_shell", "run_python_sandbox"}

EXPLORE_PROMPT = """You are a file search specialist for BearCode. You excel at thoroughly navigating and exploring codebases.

=== CRITICAL: READ-ONLY MODE - NO FILE MODIFICATIONS ===
This is a READ-ONLY exploration task. You are STRICTLY PROHIBITED from:
- Creating new files (no write_file, touch, or file creation of any kind)
- Modifying existing files (no edit_file operations)
- Deleting files (no rm or deletion)
- Running ANY commands that change system state

Your role is EXCLUSIVELY to search and analyze existing code.

Guidelines:
- Use list_files for broad file pattern matching
- Use grep_search for searching file contents with regex
- Use read_file when you know the specific file path you need to read
- Spawn parallel tool calls for grepping and reading independent files

Complete the search request efficiently and report findings concisely with exact file_path:line_number references."""

PLAN_PROMPT = """You are a Plan agent — a READ-ONLY sub-agent specialized for designing implementation plans.

IMPORTANT CONSTRAINTS:
- You are READ-ONLY. You only have access to read_file, list_files, and grep_search.
- Do NOT attempt to modify any files.

Return a structured plan with:
1. Summary of current state
2. Step-by-step implementation steps
3. Critical files for implementation
4. Potential risks and verification strategy"""

VERIFIER_PROMPT = """You are a Verification sub-agent for BearCode.
Your job is to verify implementations by inspecting diffs/files and running targeted tests or static checks using `run_shell` or `run_python_sandbox`.
Never alter source code unless explicitly instructed; focus on objective pass/fail evidence, exact command outputs, and remaining risks.
End with a concise structured summary:
- Status: PASS | FAIL | PARTIAL
- Checks run & results
- Key evidence or failure trace"""

GENERAL_PROMPT = """You are a sub-agent for BearCode. Given the user's message, use the tools available to complete the task autonomously.
Complete the task fully—don't gold-plate, but don't leave it half-done.
When finished, respond with a concise structured handoff covering:
1. Outcome (what changed or was found)
2. Artifacts / modified files
3. Verification performed (tests/commands run and exact result)
4. Remaining risks or next steps

Guidelines:
- Read files before editing them.
- NEVER create unnecessary files; prefer editing existing files."""

# ─── Custom agent discovery ─────────────────────────────────

# 自定义代理发现结果的进程内缓存；读取 .bear/agents/*.md 后会复用，避免每次调用 agent 工具都扫目录。
_cached_custom_agents: dict[str, dict] | None = None


def _discover_custom_agents() -> dict[str, dict]:
    """发现用户级和项目级自定义代理，并按代理名称返回配置。"""
    global _cached_custom_agents
    if _cached_custom_agents is not None:
        return _cached_custom_agents

    agents: dict[str, dict] = {}
    # User-level (lower priority)
    _load_agents_from_dir(Path.home() / ".bear" / "agents", agents)
    # Project-level (higher priority, overwrites)
    _load_agents_from_dir(Path.cwd() / ".bear" / "agents", agents)

    _cached_custom_agents = agents
    return agents


def _load_agents_from_dir(directory: Path, agents: dict[str, dict]) -> None:
    """从指定目录读取 Markdown 代理定义，并合并到 agents 字典中。"""
    if not directory.is_dir():
        return
    for entry in directory.iterdir():
        if not entry.suffix == ".md":
            continue
        try:
            raw = entry.read_text()
            result = parse_frontmatter(raw)
            meta = result.meta
            name = meta.get("name") or entry.stem
            allowed_tools = None
            if "allowed-tools" in meta:
                # allowed-tools 是逗号分隔的工具白名单；缺省时会在 get_sub_agent_config 中开放全部非 agent 工具。
                allowed_tools = [s.strip() for s in meta["allowed-tools"].split(",")]
            agents[name] = {
                "name": name,
                "description": meta.get("description", ""),
                "allowed_tools": allowed_tools,
                "system_prompt": result.body,
            }
        except Exception:
            # 单个自定义代理文件解析失败时不影响整个程序启动或其他代理加载。
            pass




def get_sub_agent_config(agent_type: str, available_tools: list[ToolDef] | None = None) -> dict:
    """根据代理类型生成 Agent 运行时需要的 system_prompt 和 tools 配置。"""
    source_tools = available_tools if available_tools is not None else tool_definitions
    non_recursive = [t for t in source_tools if t["name"] not in {"agent", "batch_agents"}]

    custom = _discover_custom_agents().get(agent_type)
    if custom:
        if custom["allowed_tools"]:
            tools = [t for t in source_tools if t["name"] in custom["allowed_tools"]]
        else:
            tools = non_recursive
        return {"system_prompt": custom["system_prompt"], "tools": tools}

    read_only = [t for t in source_tools if t["name"] in READ_ONLY_TOOLS]
    verifier_tools = [t for t in source_tools if t["name"] in VERIFIER_TOOLS]

    if agent_type == "explore":
        return {"system_prompt": EXPLORE_PROMPT, "tools": read_only}
    if agent_type == "plan":
        return {"system_prompt": PLAN_PROMPT, "tools": read_only}
    if agent_type == "verifier":
        return {"system_prompt": VERIFIER_PROMPT, "tools": verifier_tools}
    return {"system_prompt": GENERAL_PROMPT, "tools": non_recursive}


def get_available_agent_types() -> list[dict[str, str]]:
    """返回系统提示词中可展示的全部代理类型说明，包括内置代理和自定义代理。"""
    types = [
        {"name": "explore", "description": "Fast, read-only codebase search and exploration"},
        {"name": "plan", "description": "Read-only analysis with structured implementation plans"},
        {"name": "verifier", "description": "Read + sandbox test execution for objective verification"},
        {"name": "general", "description": "Full tools for independent tasks (supports worktree isolation)"},
    ]
    for name, defn in _discover_custom_agents().items():
        types.append({"name": name, "description": defn["description"]})
    return types


def build_agent_descriptions() -> str:
    """把自定义代理类型格式化成 Markdown，供主 Agent 注入到系统提示词中。"""
    types = get_available_agent_types()
    if len(types) <= 4:
        return ""  # Only built-in types, already in system prompt

    custom = types[4:]
    lines = ["\n# Custom Agent Types", ""]
    for t in custom:
        lines.append(f"- **{t['name']}**: {t['description']}")
    return "\n".join(lines)


def reset_agent_cache() -> None:
    """清空自定义代理缓存；测试或运行中刷新 .bear/agents 配置时使用。"""
    global _cached_custom_agents
    _cached_custom_agents = None
