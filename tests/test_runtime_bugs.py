import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from agents.agent import Agent


class _FakeOpenAIStream:
    def __init__(self, chunks):
        self._chunks = chunks

    def __aiter__(self):
        return self._gen()

    async def _gen(self):
        for c in self._chunks:
            yield c


def _make_oai_chunk(*, content=None, tool_calls=None, finish_reason=None, usage=None):
    delta = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(delta=delta, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice] if (content is not None or tool_calls is not None or finish_reason is not None) else [], usage=usage)


class TestRuntimeBugFixes(unittest.TestCase):
    def test_openai_parallel_tool_calls_execute_exactly_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "a.txt").write_text("alpha", encoding="utf-8")
            (ws / "b.txt").write_text("beta", encoding="utf-8")

            agent = Agent(
                permission_mode="bypassPermissions",
                model="gpt-4o",
                api_base="https://example.invalid/v1",
                api_key="sk-test",
                custom_system_prompt="Static prompt.",
                workspace_dir=ws,
                enable_trace=False,
                enable_checkpoints=False,
            )

            call_counter = {"n": 0}
            executed_calls = []

            async def fake_execute(name, inp):
                executed_calls.append((name, inp.get("file_path")))
                return f"ok:{inp.get('file_path')}"

            async def fake_create(**kwargs):
                call_counter["n"] += 1
                if call_counter["n"] == 1:
                    tc0 = SimpleNamespace(
                        index=0,
                        id="call_1",
                        function=SimpleNamespace(name="read_file", arguments=json.dumps({"file_path": "a.txt"})),
                    )
                    tc1 = SimpleNamespace(
                        index=1,
                        id="call_2",
                        function=SimpleNamespace(name="read_file", arguments=json.dumps({"file_path": "b.txt"})),
                    )
                    tc2 = SimpleNamespace(
                        index=2,
                        id="call_3",
                        function=SimpleNamespace(name="write_file", arguments=json.dumps({"file_path": "c.txt", "content": "hi"})),
                    )
                    return _FakeOpenAIStream([
                        _make_oai_chunk(tool_calls=[tc0, tc1, tc2]),
                        _make_oai_chunk(
                            finish_reason="tool_calls",
                            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20, prompt_cache_hit_tokens=0, prompt_tokens_details=None),
                        ),
                    ])
                return _FakeOpenAIStream([
                    _make_oai_chunk(content="All done."),
                    _make_oai_chunk(
                        finish_reason="stop",
                        usage=SimpleNamespace(prompt_tokens=150, completion_tokens=10, prompt_cache_hit_tokens=90, prompt_tokens_details=None),
                    ),
                ])

            agent._openai_client = SimpleNamespace(
                base_url="https://example.invalid/v1",
                chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)),
            )

            with patch.object(agent, "_execute_tool_call", side_effect=fake_execute):
                res = asyncio.run(agent.run_once("Read a, b and write c"))

            self.assertEqual(res["text"].strip(), "All done.")
            self.assertEqual(len(executed_calls), 3)
            self.assertEqual(
                sorted(executed_calls),
                [("read_file", "a.txt"), ("read_file", "b.txt"), ("write_file", "c.txt")],
            )
            tool_msgs = [m for m in agent._openai_messages if isinstance(m, dict) and m.get("role") == "tool"]
            self.assertEqual(len(tool_msgs), 3)
            self.assertGreater(agent.cache_stats.total_cache_read_tokens, 0)

    def test_openai_budget_exceeded_appends_matching_tool_messages(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = Agent(
                permission_mode="bypassPermissions",
                model="gpt-4o",
                api_base="https://example.invalid/v1",
                api_key="sk-test",
                max_turns=0,
                custom_system_prompt="Static prompt.",
                workspace_dir=tmp,
                enable_trace=False,
                enable_checkpoints=False,
            )

            async def fake_create(**kwargs):
                tc0 = SimpleNamespace(
                    index=0,
                    id="call_budget_1",
                    function=SimpleNamespace(name="read_file", arguments='{"file_path":"x"}'),
                )
                return _FakeOpenAIStream([
                    _make_oai_chunk(tool_calls=[tc0]),
                    _make_oai_chunk(finish_reason="tool_calls", usage=SimpleNamespace(prompt_tokens=50, completion_tokens=10, prompt_cache_hit_tokens=0, prompt_tokens_details=None)),
                ])

            agent._openai_client = SimpleNamespace(
                base_url="https://example.invalid/v1",
                chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)),
            )
            asyncio.run(agent.run_once("Trigger budget"))
            tool_msgs = [m for m in agent._openai_messages if isinstance(m, dict) and m.get("role") == "tool"]
            self.assertEqual(len(tool_msgs), 1)
            self.assertEqual(tool_msgs[0]["tool_call_id"], "call_budget_1")
            self.assertIn("skipped", tool_msgs[0]["content"].lower())

    def test_exit_plan_mode_awaits_approval_reads_file_and_updates_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            plan_file = Path(tmp) / "plan.md"
            plan_file.write_text("# Plan\nStep 1: fix bug\n", encoding="utf-8")

            agent = Agent(
                permission_mode="plan",
                model="gpt-4o",
                api_base="https://example.invalid/v1",
                api_key="sk-test",
                custom_system_prompt="Base",
                workspace_dir=tmp,
                enable_trace=False,
                enable_checkpoints=False,
            )
            agent._plan_file_path = str(plan_file)
            received = {}

            async def approve(content: str):
                received["content"] = content
                return {"choice": "execute"}

            agent.set_plan_approval_fn(approve)
            out = asyncio.run(agent._execute_plan_mode_tool("exit_plan_mode"))
            self.assertIn("Step 1: fix bug", received["content"])
            self.assertIn("Step 1: fix bug", out)
            self.assertEqual(agent.permission_mode, "acceptEdits")

    def test_batch_agents_propagate_credentials_and_run_concurrently(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = Agent(
                permission_mode="bypassPermissions",
                model="claude-sonnet-4-6",
                anthropic_base_url="https://proxy.example/anthropic",
                api_key="sk-secret-propagated",
                max_turns=20,
                custom_system_prompt="Parent",
                workspace_dir=tmp,
                enable_trace=False,
                enable_checkpoints=False,
            )
            seen = []

            async def fake_run_once(self_sub, prompt):
                seen.append({
                    "prompt": prompt,
                    "api_key": self_sub._api_key,
                    "anthropic_base_url": self_sub._anthropic_base_url,
                    "max_turns": self_sub.max_turns,
                })
                return {"text": f"done:{prompt}", "tokens": {"input": 10, "output": 5}}

            with patch.object(Agent, "run_once", new=fake_run_once):
                raw = asyncio.run(
                    agent._execute_batch_agents_tool({
                        "tasks": [
                            {"type": "explore", "description": "scan a", "prompt": "task-a"},
                            {"type": "verifier", "description": "scan b", "prompt": "task-b"},
                        ]
                    })
                )
            parsed = json.loads(raw)
            self.assertEqual(parsed["count"], 2)
            self.assertEqual(len(seen), 2)
            for item in seen:
                self.assertEqual(item["api_key"], "sk-secret-propagated")
                self.assertEqual(item["anthropic_base_url"], "https://proxy.example/anthropic")
                self.assertEqual(item["max_turns"], 15)


if __name__ == "__main__":
    unittest.main()
