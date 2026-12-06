import json
import unittest
from pathlib import Path

from agents.online_skill_eval import evaluate_execution_grounded_gate
from agents.retrieval import HybridRetriever, RetrievalDocument, build_repo_symbol_map
from agents.session_memory import parse_folded_memory
from agents.skills import _skill_utility_factor


class TestRetrievalMemoryAndEvolution(unittest.TestCase):
    def test_hybrid_retriever_prefers_relevant_and_penalizes_junk(self):
        docs = [
            RetrievalDocument(
                doc_id="junk-skill",
                title="zhangxuefeng-perspective",
                meta_text="|",
                body_text="一些无关内容 报告 问题 建议",
                payload="junk",
                utility_factor=_skill_utility_factor(
                    "zhangxuefeng-perspective",
                    {"zhangxuefeng-perspective": {"retrieved": 15, "relevant": 0, "used": 0}},
                ),
            ),
            RetrievalDocument(
                doc_id="api-auth",
                title="api-token-authentication",
                meta_text="Authenticate user via GetUserToken before calling AddAgenda or AddMeeting",
                body_text="Always call GetUserToken(username, password) first to acquire token.",
                payload="auth",
                utility_factor=1.1,
            ),
            RetrievalDocument(
                doc_id="gov-report",
                title="政府报告撰写-正式书面化与政策结合",
                meta_text="撰写政府工作报告、经济形势分析，使用正式书面语并结合国家宏观政策",
                body_text="突出高质量发展、稳中求进、新质生产力等政策表述，控制篇幅500字左右。",
                payload="gov",
                utility_factor=1.1,
            ),
        ]
        retriever = HybridRetriever(docs)
        hits_gov = retriever.search("帮我写一份500字经济政府工作报告", limit=3, min_score=0.05)
        self.assertTrue(hits_gov)
        self.assertEqual(hits_gov[0]["doc"].doc_id, "gov-report")

        hits_api = retriever.search("How do I call AddAgenda with user authentication token?", limit=3, min_score=0.05)
        self.assertTrue(hits_api)
        self.assertEqual(hits_api[0]["doc"].doc_id, "api-auth")

    def test_repo_symbol_map_parses_agents_directory(self):
        repo_root = Path(__file__).resolve().parent.parent / "agents"
        sym_map = build_repo_symbol_map(repo_root, max_files=20, max_lines=30)
        self.assertIn("agent.py", sym_map)
        self.assertIn("class Agent", sym_map)

    def test_parse_folded_memory_includes_evidence_ledger(self):
        raw = json.dumps({
            "episode_memory": {"task_description": "Fix bug", "key_events": [], "current_progress": "50%"},
            "working_memory": {"immediate_goal": "Run tests", "current_challenges": "", "next_actions": []},
            "tool_memory": {"tools_used": [], "derived_rules": ["Read before edit"]},
            "evidence_ledger": {
                "verified_files": [{"path": "agents/agent.py", "summary": "Checked loop"}],
                "executed_commands": [{"command": "python -m unittest", "outcome": "pass"}],
                "failed_hypotheses": ["Not a timeout bug"],
            },
        })
        parsed = parse_folded_memory(raw)
        self.assertEqual(parsed["evidence_ledger"]["verified_files"][0]["path"], "agents/agent.py")
        self.assertEqual(parsed["evidence_ledger"]["failed_hypotheses"], ["Not a timeout bug"])

    def test_execution_grounded_promotion_gate(self):
        gate = evaluate_execution_grounded_gate(
            baseline_runs=[{"passed": True, "tool_calls": 6, "total_tokens": 3000}, {"passed": False, "tool_calls": 8, "total_tokens": 4500}],
            candidate_runs=[{"passed": True, "tool_calls": 4, "total_tokens": 2100}, {"passed": True, "tool_calls": 5, "total_tokens": 2400}],
        )
        self.assertTrue(gate["promoted"])
        self.assertEqual(gate["pass_delta"], 0.5)
        self.assertLess(gate["step_delta"], 0)


if __name__ == "__main__":
    unittest.main()
