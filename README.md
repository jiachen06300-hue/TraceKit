# Bear Agent

本机学习请先阅读 [学习入口](学习入口.md)。Mac 上可双击 `启动小熊.command`，双击 `检查环境.command` 可进行离线环境检查。

Bear Agent 是一个基于 Python 实现的通用 **Agent Runtime**。它不是简单的命令行聊天工具，而是一个可运行、可阅读、可扩展的本地 runtime：统一编排模型推理、工具调用、权限控制、长期记忆、Skills、自进化、MCP 外部工具、子 Agent 和会话恢复。

项目重点是 **Harness**。模型只负责推理和提出工具调用意图，真正的环境操作由 Runtime 统一做权限判断、工具执行、结果回写、上下文压缩和经验沉淀。它适合学习通用 Agent 的底层机制，也适合作为个人 Agent、项目分析助手或领域 Agent 的二次开发基础。

## 核心亮点

- **KV-Cache 友好的 Agentic Harness**：冻结静态系统前缀与顶层工具 Schema，动态状态通过尾部 `<system-reminder>` 瞬态注入；支持 Anthropic `ephemeral` 断点（兼容不支持的代理自动回退）、`cache_read_input_tokens` / `cached_tokens` 命中率监控以及本地 Token 估算双轨兜底。
- **沙箱隔离、事务回滚与 Worktree 并发**：内置环境变量脱敏（剥离 API Key/Token）、结构化命令安全审计、`host` / `seatbelt` / `docker` 沙箱执行、`run_python_sandbox`（Programmatic Tool Calling）、步级事务快照与 `/undo` 一键回滚，以及基于 Git Worktree 隔离的并行子 Agent（`batch_agents`）。
- **混合检索与 AST Repo Map**：基于“字段加权 BM25 + TF-IDF Cosine + RRF 融合 + 使用效用惩罚”的 `HybridRetriever`，以及基于 Python `ast` 的仓库符号索引，取代单一字符 2-gram 匹配。
- **Evidence-Ledger 结构化会话折叠**：通过 `episode_memory`、`working_memory`、`tool_memory` 与 `evidence_ledger` 保留长程状态与已核验文件证据，避免压缩后盲目修改。
- **可验证闭环与可执行评估**：记录完整执行轨迹到 `.bear/traces/*.jsonl`（附带 `trace_viewer.html` 与 `/trace` HTML 导出），并提供基于 `data/API-Bank/` 真实 Python API 沙箱的可复现对比评测（`python3 -m eval.run_eval`）。
- **OpenAI / Anthropic 双协议 + MCP + Skills 自进化**：统一编排工具调用、Plan Mode 审批、stdio JSON-RPC MCP（通过 `call_deferred_tool` 按需路由保持前缀稳定）以及轨迹感知的 Skills 演化。

## 项目架构

![Bear Agent 总体架构](wiki/assets/architecture/01-overall-architecture.svg)

核心运行链路：

```text
用户输入
  -> agents/main.py
  -> Agent.chat()
  -> 构建 Prompt / 检索 Skills / 预取 Memory / 初始化 MCP
  -> 调用 OpenAI-compatible 或 Anthropic-compatible 模型
  -> 模型返回文本或 tool call
  -> Runtime 做权限检查
  -> 执行工具 / Skill / MCP / 子 Agent
  -> tool result 回写模型
  -> 保存 Session
  -> 后台执行 Skill usage tracking 和 online skill evolution
```

## 目录结构

```text
BearCode/
├── agents/
│   ├── main.py                    # CLI 入口、REPL（含 /undo, /trace）、参数解析（含 --sandbox）
│   ├── agent.py                   # KV-Cache 稳定前缀 Runtime、双协议循环、并行 Worktree 子 Agent
│   ├── context_cache.py           # Prefix 冻结、Anthropic Cache 断点、命中率统计与双轨 Token 估算
│   ├── sandbox.py                 # 环境密钥脱敏、命令安全检查、Seatbelt/Docker 沙箱、Checkpoint/Rollback、Git Worktree
│   ├── tools.py                   # 内置工具、Session 级 ToolRegistry、run_python_sandbox、rollback_checkpoint
│   ├── retrieval.py               # HybridRetriever（BM25 + Cosine + RRF + 效用惩罚）与 AST Repo Map
│   ├── trace.py                   # JSONL ExecutionTracer 与单页 HTML Trace 导出
│   ├── prompt.py                  # 静态 System Prompt 构建与按需 Git 状态差量
│   ├── skills.py                  # Skills 加载、Hybrid 检索、inline / fork 执行
│   ├── online_skill_evolution.py  # 轨迹感知在线 Skill 抽取和 add/merge/discard 决策
│   ├── online_skill_eval.py       # 在线 Skill 评测与 Execution-Grounded Promotion Gate
│   ├── skill_evolution.py         # Skill 落盘、版本快照、审计统计
│   ├── session_memory.py          # 含 Evidence Ledger 的三层结构化会话记忆折叠
│   ├── memory.py                  # 长期记忆系统
│   ├── mcp_client.py              # MCP stdio JSON-RPC 客户端
│   ├── subagent.py                # explore / plan / verifier / general 子 Agent 配置
│   ├── session.py                 # 会话保存与恢复
│   └── ui.py                      # 终端 UI 与 Cache Hit Rate 展示
├── eval/
│   ├── apibank_sandbox.py         # 隔离的 API-Bank Python 沙箱环境与确定性评测器
│   └── run_eval.py                # baseline / folded / self_evolving 消融评测脚本
├── tests/                         # unittest 单元与集成测试套件
├── trace_viewer.html              # 本地交互式 JSONL Trace 可视化看板
├── .bear/                         # Skills、折叠状态、Checkpoint、Trace 运行产物
├── wiki/                          # 项目文档中心
├── Dockerfile
├── requirements.txt
└── README.md
```

## 快速启动

### 1. 准备环境

推荐环境：

- Python 3.11+
- macOS / Linux
- Git
- ripgrep，可选但推荐
- 一个 OpenAI-compatible 或 Anthropic-compatible 模型接口

安装依赖：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. 配置 `.env`

项目会自动读取当前目录或父目录中的 `.env`。

Anthropic-compatible 示例：

```env
APIKEY=sk-your-api-key
API=https://your-host/anthropic
MODEL=claude-sonnet-4-6
```

OpenAI-compatible 示例：

```env
OPENAI_API_KEY=sk-your-api-key
OPENAI_BASE_URL=https://your-host/v1
MODEL=gpt-4o
```

也可以使用通用变量：

```env
APIKEY=sk-your-api-key
API=https://your-host/v1
MODEL=deepseek-chat
```

协议判断规则：

- `API` 或 `--api-base` 路径包含 `/anthropic` 时，按 Anthropic-compatible 调用。
- 否则有 OpenAI base URL 时，按 OpenAI-compatible 调用。
- `--model` 会覆盖 `.env` 中的 `MODEL`。

### 3. 启动 REPL

```bash
python3 -m agents.main
```

启动后直接输入任务，例如：

```text
阅读这个项目，告诉我 agent loop 是怎么跑起来的
```

### 4. 执行一次性任务

```bash
python3 -m agents.main "总结这个项目的目录结构和核心模块"
```

### 5. 使用 Plan Mode

Plan Mode 适合重构、复杂修复和多文件修改。它会先只读分析和写计划，用户审批后再执行。

```bash
python3 -m agents.main --plan "分析 Skills 检索逻辑应该如何优化"
```

REPL 中也可以输入：

```text
/plan
```

### 6. 恢复最近会话

```bash
python3 -m agents.main --resume
```

## Skills 自进化

Bear Agent 的核心特色是 **Skills 自进化**。它可以从用户明确反馈中抽取未来可复用的规则，并自动新增或合并到项目级或用户级 `SKILL.md`。

### 1. 开启自动自进化

默认 `BEAR_AUTO_SKILL_EVOLUTION` 是开启的。为了明确配置，建议在 `.env` 中写：

```env
BEAR_AUTO_SKILL_EVOLUTION=1
BEAR_AUTO_SKILL_TARGET=project
```

含义：

- `BEAR_AUTO_SKILL_EVOLUTION=1`：启用在线 Skill 自进化。
- `BEAR_AUTO_SKILL_TARGET=project`：自动新增的 Skill 写入当前项目 `.bear/skills/`。

如果希望沉淀为所有项目共享的个人 Skill：

```env
BEAR_AUTO_SKILL_TARGET=user
```

对应路径：

```text
project: <project>/.bear/skills/<skill_name>/SKILL.md
user:    ~/.bear/skills/<skill_name>/SKILL.md
```

### 2. 用允许写入的权限模式启动

后台自动写入 Skill 需要当前权限模式允许写文件。推荐使用：

```bash
BEAR_AUTO_SKILL_EVOLUTION=1 \
BEAR_AUTO_SKILL_TARGET=project \
python3 -m agents.main --accept-edits
```

也可以使用更激进的模式：

```bash
python3 -m agents.main --yolo
```

不建议长期默认使用 `--yolo`，因为它会跳过确认。日常推荐 `--accept-edits`。

### 3. 给出可复用反馈

自进化不是把每一句话都写成 Skill。它只适合沉淀稳定、明确、未来同类任务仍适用的规则。

不太适合沉淀：

```text
帮我写一篇 500 字政府报告。
```

适合沉淀：

```text
以后写政府报告、工作汇报、调研材料时，默认先给可直接使用的初稿，不要连续追问；结构按“标题、背景、主要情况、问题分析、工作举措、下一步计划”组织，语言要正式克制。
```

适合演化已有 Skill：

```text
以后这类政府报告还要加入关键数据指标，不能只写概念性表述。
```

### 4. 自进化链路如何工作

```text
第 N 轮用户任务
  -> Agent 输出结果
  -> 保存 pending extraction window
第 N+1 轮用户反馈
  -> 合并进上一轮 window
  -> online_ingest()
  -> Extractor 抽取候选 Skill
  -> Maintainer 判断 add / merge / discard
  -> create_skill_file() 或 evolve_skill_file()
  -> 写入 SKILL.md
  -> 记录 provenance、usage stats 和版本快照
```

核心文件：

```text
agents/agent.py
agents/online_skill_evolution.py
agents/skills.py
agents/skill_evolution.py
```

审计产物：

```text
.bear/skill-evolution/usage.jsonl
.bear/skill-evolution/online_provenance.jsonl
.bear/skill-evolution/online_skill_provenance.json
.bear/skill-evolution/skill_usage_stats.json
.bear/skill-evolution/history/
```

## 测试与可复现评测

### 运行单元测试

```bash
python3 -m unittest discover -s tests -v
```

### 运行 API-Bank 沙箱消融评测

离线确定性自检（不消耗 API）：

```bash
python3 -m eval.run_eval --mock --limit 10
```

真实模型对比评测（对比 `baseline` / `folded` / `self_evolving` 的 Pass@1、平均工具调用步数与 KV Cache 命中率）：

```bash
python3 -m eval.run_eval --mode all --limit 20
```

## 更多文档

- [从0到1学习了解项目](wiki/从0到1学习了解项目.md)
- [架构设计](wiki/架构设计.md)
- [核心源码阅读指南](wiki/核心源码阅读指南.md)
- [技术亮点](wiki/技术亮点.md)
- [Skills自进化逻辑与实现思路](wiki/Skills自进化逻辑与实现思路.md)

