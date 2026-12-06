"""Reproducible CLI evaluation runner for BearCode (API-Bank ablation across baseline / folded / self_evolving)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import tempfile
import time
from pathlib import Path
from typing import Any

from dotenv import find_dotenv, load_dotenv

from agents.agent import Agent
from agents.main import _resolve_api_config
from eval.apibank_sandbox import APIBankSandbox, load_apibank_api_classes, load_apibank_tasks


DISTRACTOR_APIS = [
    "Calculator",
    "GetToday",
    "Dictionary",
    "Translate",
    "QueryBalance",
    "QueryStock",
    "AddAlarm",
    "QueryAgenda",
]


async def _run_single_task(
    *,
    task: dict[str, Any],
    api_classes: dict[str, type],
    mode: str,
    model: str,
    api_base: str | None,
    anthropic_base_url: str | None,
    api_key: str | None,
    context_window_override: int | None,
    mock: bool,
    workspace_dir: Path,
) -> dict[str, Any]:
    sandbox = APIBankSandbox(api_classes=api_classes)
    # Give required APIs + distractors so tool selection is realistic.
    tool_names = list(dict.fromkeys(task["required_apis"] + DISTRACTOR_APIS))
    api_tools = sandbox.get_tool_definitions(tool_names)

    if mock:
        # Offline deterministic simulator to verify grader, sandbox DB, and reporting pipeline.
        for call in task["expected_calls"]:
            sandbox.call_api(call["api_name"], call["param_dict"])
        grade = sandbox.grade_against_groundtruth(task["expected_calls"])
        est_in = 1400 * len(task["expected_calls"])
        est_cache = 900 * max(0, len(task["expected_calls"]) - 1) if mode != "baseline" else 0
        return {
            "task_id": task["task_id"],
            "mode": mode,
            "passed": grade["passed"],
            "strict_passed": grade["strict_passed"],
            "tool_calls": len(sandbox.call_history),
            "expected_calls": len(task["expected_calls"]),
            "input_tokens": est_in,
            "output_tokens": 180 * len(task["expected_calls"]),
            "cache_read_tokens": est_cache,
            "cache_hit_rate": round(est_cache / est_in, 4) if est_in else 0.0,
            "folds": 1 if mode in ("folded", "self_evolving") else 0,
            "error": "",
        }

    async def _exec_api(name: str, inp: dict[str, Any]) -> str:
        res = sandbox.call_api(name, inp)
        return json.dumps(res, ensure_ascii=False)

    system_prompt = (
        "You are an API orchestration agent in BearCode.\n"
        "Use the provided API tools to satisfy the user's request.\n"
        "If an API requires a `token`, call `GetUserToken` first using credentials from the conversation.\n"
        "Once all required API calls succeed, concisely confirm completion."
    )
    if mode in ("folded", "self_evolving"):
        # Include compact_context when evaluating folding/self_evolving modes.
        from agents.tools import tool_definitions

        compact_def = next((t for t in tool_definitions if t["name"] == "compact_context"), None)
        if compact_def:
            api_tools.append(compact_def)

    agent = Agent(
        permission_mode="bypassPermissions",
        model=model,
        api_base=api_base,
        anthropic_base_url=anthropic_base_url,
        api_key=api_key,
        custom_system_prompt=None if mode == "self_evolving" else system_prompt,
        custom_tools=api_tools,
        custom_tool_executor=_exec_api,
        max_turns=10,
        workspace_dir=workspace_dir,
        enable_trace=True,
        enable_checkpoints=False,
        context_window_override=context_window_override,
    )

    err = ""
    try:
        await agent.run_once(task["prompt"])
        if mode == "self_evolving":
            await agent.drain_background_skill_tasks()
    except Exception as exc:
        err = str(exc)

    grade = sandbox.grade_against_groundtruth(task["expected_calls"])
    usage = agent.get_token_usage()
    return {
        "task_id": task["task_id"],
        "mode": mode,
        "passed": grade["passed"],
        "strict_passed": grade["strict_passed"],
        "tool_calls": len(sandbox.call_history),
        "expected_calls": len(task["expected_calls"]),
        "input_tokens": usage["input"],
        "output_tokens": usage["output"],
        "cache_read_tokens": usage["cache_read"],
        "cache_hit_rate": usage["cache_hit_rate"],
        "folds": agent._fold_count,
        "error": err,
    }


def summarize_mode_results(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"count": 0, "pass_at_1": 0.0, "strict_pass_at_1": 0.0}
    passed = sum(1 for r in rows if r.get("passed"))
    strict = sum(1 for r in rows if r.get("strict_passed"))
    tot_calls = sum(int(r.get("tool_calls", 0) or 0) for r in rows)
    tot_in = sum(int(r.get("input_tokens", 0) or 0) for r in rows)
    tot_cache = sum(int(r.get("cache_read_tokens", 0) or 0) for r in rows)
    tot_out = sum(int(r.get("output_tokens", 0) or 0) for r in rows)
    tot_folds = sum(int(r.get("folds", 0) or 0) for r in rows)
    return {
        "count": n,
        "passed": passed,
        "pass_at_1": round(passed / n, 4),
        "strict_pass_at_1": round(strict / n, 4),
        "avg_tool_calls": round(tot_calls / n, 2),
        "avg_input_tokens": round(tot_in / n, 1),
        "avg_output_tokens": round(tot_out / n, 1),
        "cache_hit_rate": round(tot_cache / tot_in, 4) if tot_in > 0 else 0.0,
        "total_folds": tot_folds,
    }


async def run_apibank_eval(
    *,
    modes: list[str],
    limit: int = 10,
    model: str | None = None,
    context_window: int | None = None,
    mock: bool = False,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    env_path = find_dotenv(usecwd=True)
    if env_path:
        load_dotenv(env_path, override=False)

    resolved_model = model or os.environ.get("MODEL") or "deepseek-chat"
    api_base, api_key, use_openai = _resolve_api_config(None)
    if not mock and not api_key:
        raise RuntimeError("API key required for live eval. Pass --mock for offline sandbox verification.")

    api_classes = load_apibank_api_classes()
    tasks = load_apibank_tasks(limit=limit)
    if not tasks:
        raise RuntimeError("No API-Bank tasks found under data/API-Bank/lv1-lv2-samples/level-1-given-desc-e2e.")

    results_by_mode: dict[str, list[dict[str, Any]]] = {}
    summary_by_mode: dict[str, dict[str, Any]] = {}

    with tempfile.TemporaryDirectory(prefix="bear_eval_") as tmp_ws:
        ws_path = Path(tmp_ws)
        for mode in modes:
            rows: list[dict[str, Any]] = []
            for task in tasks:
                row = await _run_single_task(
                    task=task,
                    api_classes=api_classes,
                    mode=mode,
                    model=resolved_model,
                    api_base=api_base if use_openai else None,
                    anthropic_base_url=api_base if not use_openai else None,
                    api_key=api_key,
                    context_window_override=context_window,
                    mock=mock,
                    workspace_dir=ws_path,
                )
                rows.append(row)
            results_by_mode[mode] = rows
            summary_by_mode[mode] = summarize_mode_results(rows)

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": "API-Bank (lv1-lv2-e2e)",
        "mock": mock,
        "model": resolved_model if not mock else "mock-deterministic",
        "task_count": len(tasks),
        "summary": summary_by_mode,
        "runs": results_by_mode,
    }

    out_root = output_dir or (Path(__file__).resolve().parent / "results")
    out_root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
    out_file = out_root / f"apibank_{'mock' if mock else 'live'}_{stamp}.json"
    out_file.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report["report_file"] = str(out_file)
    return report


def format_report_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# BearCode Eval Report — {report['dataset']}",
        f"- Mode: `{'mock' if report.get('mock') else 'live'}` | Model: `{report.get('model')}` | Tasks: `{report.get('task_count')}`",
        "",
        "| Mode | Pass@1 | Strict Pass@1 | Avg Tool Calls | Avg Input Tokens | KV Cache Hit Rate | Folds |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, stats in (report.get("summary") or {}).items():
        lines.append(
            f"| {mode} | {stats['pass_at_1']*100:.1f}% | {stats['strict_pass_at_1']*100:.1f}% "
            f"| {stats['avg_tool_calls']:.2f} | {stats['avg_input_tokens']:.0f} "
            f"| {stats['cache_hit_rate']*100:.1f}% | {stats['total_folds']} |"
        )
    if report.get("report_file"):
        lines.append(f"\nSaved artifact: `{report['report_file']}`")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run reproducible BearCode sandbox benchmarks.")
    parser.add_argument("--mode", default="all", choices=["baseline", "folded", "self_evolving", "all"])
    parser.add_argument("--limit", type=int, default=10, help="Number of tasks to evaluate")
    parser.add_argument("--model", default=None, help="Override model")
    parser.add_argument("--context-window", type=int, default=None, help="Override context window size for folding stress tests")
    parser.add_argument("--mock", action="store_true", help="Run offline deterministic sandbox verification without API calls")
    args = parser.parse_args()

    modes = ["baseline", "folded", "self_evolving"] if args.mode == "all" else [args.mode]
    report = asyncio.run(
        run_apibank_eval(
            modes=modes,
            limit=args.limit,
            model=args.model,
            context_window=args.context_window,
            mock=args.mock,
        )
    )
    print(format_report_markdown(report))


if __name__ == "__main__":
    main()
