import asyncio
import json
import tempfile
import unittest
from types import SimpleNamespace

from agents.agent import Agent
from agents.context_cache import (
    CacheStats,
    apply_anthropic_cache_breakpoints,
    build_runtime_delta_reminder,
    estimate_messages_tokens,
    inject_ephemeral_tail_reminder,
    is_cache_control_unsupported_error,
)
from agents.tools import ToolRegistry, tool_definitions


class TestKVCacheArchitecture(unittest.TestCase):
    def test_system_prompt_prefix_remains_byte_identical_across_tool_outcomes(self):
        with tempfile.TemporaryDirectory() as tmp:
            agent = Agent(
                permission_mode="bypassPermissions",
                model="gpt-4o",
                api_base="https://example.invalid/v1",
                api_key="sk-test",
                workspace_dir=tmp,
                enable_trace=False,
                enable_checkpoints=False,
            )
            initial_system = agent._system_prompt
            initial_oai_sys = agent._openai_messages[0]["content"]

            agent._record_tool_outcome("run_shell", False)
            agent._record_tool_outcome("run_shell", False)
            agent._record_tool_outcome("run_shell", False)
            agent.last_input_token_count = 150000

            self.assertEqual(agent._system_prompt, initial_system)
            self.assertEqual(agent._openai_messages[0]["content"], initial_oai_sys)

            reminder = agent._build_outgoing_reminder()
            self.assertIn("Tool error streak=3", reminder)
            outgoing = inject_ephemeral_tail_reminder(
                [{"role": "user", "content": "hello"}],
                reminder,
            )
            self.assertIn("Tool error streak=3", outgoing[-1]["content"])

    def test_apply_anthropic_cache_breakpoints_non_mutating(self):
        orig_msgs = [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
            {"role": "user", "content": "second"},
        ]
        tools = [{"name": "read_file", "description": "read", "input_schema": {"type": "object"}}]
        sys_p, tools_p, msgs_p = apply_anthropic_cache_breakpoints(
            system_prompt="System prefix",
            tools=tools,
            messages=orig_msgs,
            enable_cache=True,
        )
        self.assertIsInstance(sys_p, list)
        self.assertEqual(sys_p[0]["cache_control"], {"type": "ephemeral"})
        self.assertEqual(tools_p[-1]["cache_control"], {"type": "ephemeral"})
        self.assertEqual(msgs_p[0]["content"][0]["cache_control"], {"type": "ephemeral"})
        # Original structures untouched
        self.assertNotIn("cache_control", tools[0])
        self.assertIsInstance(orig_msgs[0]["content"], str)

    def test_cache_stats_and_token_estimator(self):
        cs = CacheStats()
        cs.record_anthropic_usage(
            SimpleNamespace(
                input_tokens=200,
                cache_read_input_tokens=1800,
                cache_creation_input_tokens=0,
                output_tokens=100,
            )
        )
        self.assertEqual(cs.total_input_tokens, 2000)
        self.assertAlmostEqual(cs.cache_hit_rate, 0.9, places=4)

        cs.record_openai_usage({
            "prompt_tokens": 1000,
            "completion_tokens": 50,
            "prompt_tokens_details": {"cached_tokens": 600},
        })
        self.assertEqual(cs.total_cache_read_tokens, 2400)

        est = estimate_messages_tokens(
            [{"role": "user", "content": "你好世界 hello world " * 50}],
            system_prompt="system",
            tools=tool_definitions[:2],
        )
        self.assertGreater(est, 100)

    def test_is_cache_control_unsupported_detection(self):
        err = Exception("invalid cache_control parameter")
        err.status_code = 400
        self.assertTrue(is_cache_control_unsupported_error(err))

    def test_tool_registry_keeps_api_schemas_static(self):
        reg = ToolRegistry(tool_definitions)
        before = json.dumps(reg.get_static_api_tools(), sort_keys=True)
        reg.register_deferred_tools([
            {"name": "mcp__demo__ping", "description": "Ping remote server", "input_schema": {"type": "object"}, "deferred": True}
        ])
        after = json.dumps(reg.get_static_api_tools(), sort_keys=True)
        self.assertEqual(before, after)
        matches = reg.search_deferred("ping")
        self.assertEqual([m["name"] for m in matches], ["mcp__demo__ping"])


if __name__ == "__main__":
    unittest.main()
