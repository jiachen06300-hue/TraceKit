"""Isolated API-Bank sandbox environment, tool adapter, and deterministic trajectory grader."""

from __future__ import annotations

import copy
import importlib.util
import inspect
import json
import sys
from pathlib import Path
from typing import Any

from agents.retrieval import HybridRetriever, RetrievalDocument


REPO_ROOT = Path(__file__).resolve().parent.parent
APIS_DIR = REPO_ROOT / "data" / "API-Bank" / "apis"
INIT_DB_DIR = REPO_ROOT / "data" / "API-Bank" / "init_database"
SAMPLES_E2E_DIR = REPO_ROOT / "data" / "API-Bank" / "lv1-lv2-samples" / "level-1-given-desc-e2e"
SAMPLES_L2_DIR = REPO_ROOT / "data" / "API-Bank" / "lv1-lv2-samples" / "level-2-toolsearcher"


def _load_init_databases(init_db_dir: Path = INIT_DB_DIR) -> dict[str, Any]:
    dbs: dict[str, Any] = {}
    if not init_db_dir.is_dir():
        return dbs
    for f in sorted(init_db_dir.glob("*.json")):
        try:
            dbs[f.stem] = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            dbs[f.stem] = {}
    return dbs


def load_apibank_api_classes(apis_dir: Path = APIS_DIR) -> dict[str, type]:
    """Load pure-Python API subclasses from API-Bank (excluding heavy sentence-transformers ToolSearcher)."""
    if str(apis_dir) not in sys.path:
        sys.path.insert(0, str(apis_dir))
    api_mod = importlib.import_module("api")
    base_cls = getattr(api_mod, "API")

    classes: dict[str, type] = {}
    skip = {"__init__.py", "api.py", "tool_search.py"}
    for path in sorted(apis_dir.glob("*.py")):
        if path.name in skip:
            continue
        mod_name = f"apibank_mod_{path.stem}"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, str(path))
            if spec is None or spec.loader is None:
                continue
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            for attr in dir(module):
                obj = getattr(module, attr)
                if isinstance(obj, type) and issubclass(obj, base_cls) and obj is not base_cls:
                    classes[obj.__name__] = obj
        except Exception:
            continue
    return classes


_TYPE_MAP = {
    "str": "string",
    "string": "string",
    "int": "integer",
    "integer": "integer",
    "float": "number",
    "number": "number",
    "bool": "boolean",
    "boolean": "boolean",
    "list": "array",
    "array": "array",
    "dict": "object",
    "object": "object",
}


def api_class_to_tool_def(cls: type) -> dict[str, Any]:
    """Convert an API-Bank API class metadata into an Anthropic/BearCode ToolDef schema."""
    props: dict[str, Any] = {}
    required: list[str] = []
    raw_params = getattr(cls, "input_parameters", {}) or {}
    for pname, pinfo in raw_params.items():
        if not isinstance(pinfo, dict):
            continue
        ptype = _TYPE_MAP.get(str(pinfo.get("type") or "string").lower(), "string")
        props[pname] = {
            "type": ptype,
            "description": str(pinfo.get("description") or pname),
        }
        required.append(pname)
    return {
        "name": cls.__name__,
        "description": str(getattr(cls, "description", "") or cls.__name__),
        "input_schema": {
            "type": "object",
            "properties": props,
            "required": required,
        },
    }


class HybridToolSearcher:
    """Lightweight replacement for API-Bank's ToolSearcher using BearCode's HybridRetriever."""

    name = "ToolSearcher"
    description = "Search available API-Bank tools by capability keywords."

    def __init__(self, api_classes: dict[str, type]):
        self.api_classes = api_classes
        docs = [
            RetrievalDocument(
                doc_id=name,
                title=name,
                meta_text=str(getattr(cls, "description", "") or ""),
                body_text=json.dumps(getattr(cls, "input_parameters", {}) or {}, ensure_ascii=False),
                payload=cls,
            )
            for name, cls in api_classes.items()
        ]
        self.retriever = HybridRetriever(docs)

    def call(self, keywords: str) -> dict[str, Any]:
        hits = self.retriever.search(keywords, limit=5, min_score=0.02)
        matches = [
            {
                "name": h["doc"].doc_id,
                "description": h["doc"].meta_text,
                "input_parameters": getattr(h["doc"].payload, "input_parameters", {}),
                "score": h["score"],
            }
            for h in hits
        ]
        return {
            "api_name": "ToolSearcher",
            "input": {"keywords": keywords},
            "output": matches,
            "exception": None,
        }


class APIBankSandbox:
    """Isolated per-task execution sandbox for API-Bank tool trajectories."""

    def __init__(self, api_classes: dict[str, type] | None = None, base_dbs: dict[str, Any] | None = None):
        self.api_classes = api_classes if api_classes is not None else load_apibank_api_classes()
        self.databases = copy.deepcopy(base_dbs if base_dbs is not None else _load_init_databases())
        self.instances: dict[str, Any] = {}
        self.call_history: list[dict[str, Any]] = []
        self._init_instances()

    def _init_instances(self) -> None:
        check_token_cls = self.api_classes.get("CheckToken")
        account_db = self.databases.get("Account", {})
        token_checker = check_token_cls(init_database=account_db) if check_token_cls else None

        for name, cls in self.api_classes.items():
            db_name = getattr(cls, "database_name", None)
            db = self.databases.get(db_name) if db_name else None
            sig = inspect.signature(cls.__init__)
            kwargs: dict[str, Any] = {}
            if "init_database" in sig.parameters and db is not None:
                kwargs["init_database"] = db
            if "token_checker" in sig.parameters and token_checker is not None:
                kwargs["token_checker"] = token_checker
            try:
                self.instances[name] = cls(**kwargs)
            except Exception:
                try:
                    self.instances[name] = cls()
                except Exception:
                    continue
        self.instances["ToolSearcher"] = HybridToolSearcher(self.api_classes)

    def get_tool_definitions(self, api_names: list[str] | None = None) -> list[dict[str, Any]]:
        selected = api_names if api_names is not None else sorted(self.instances.keys())
        defs: list[dict[str, Any]] = []
        for name in selected:
            if name == "ToolSearcher":
                defs.append({
                    "name": "ToolSearcher",
                    "description": HybridToolSearcher.description,
                    "input_schema": {
                        "type": "object",
                        "properties": {"keywords": {"type": "string", "description": "Search keywords"}},
                        "required": ["keywords"],
                    },
                })
            elif name in self.api_classes:
                defs.append(api_class_to_tool_def(self.api_classes[name]))
        return defs

    def call_api(self, api_name: str, params: dict[str, Any]) -> dict[str, Any]:
        inst = self.instances.get(api_name)
        if inst is None:
            resp = {
                "api_name": api_name,
                "input": params,
                "output": None,
                "exception": f"Unknown API: {api_name}",
            }
            self.call_history.append(resp)
            return resp
        try:
            resp = inst.call(**(params or {}))
        except Exception as exc:
            resp = {
                "api_name": api_name,
                "input": params,
                "output": None,
                "exception": str(exc),
            }
        if isinstance(resp, dict) and "api_name" not in resp:
            resp["api_name"] = api_name
        self.call_history.append(resp)
        return resp

    def grade_against_groundtruth(self, expected_calls: list[dict[str, Any]]) -> dict[str, Any]:
        """Deterministically evaluate executed API calls against expected API-Bank groundtruth calls."""
        if not expected_calls:
            return {"passed": True, "matched": 0, "expected": 0, "details": []}

        details: list[dict[str, Any]] = []
        matched_indices: set[int] = set()
        strict_matched = 0

        for gt in expected_calls:
            gt_name = gt.get("api_name", "")
            gt_result = gt.get("result") or {}
            inst = self.instances.get(gt_name)
            found_strict = False
            found_relaxed = False
            for idx, actual in enumerate(self.call_history):
                if idx in matched_indices:
                    continue
                if actual.get("api_name") != gt_name:
                    continue
                is_strict = False
                if inst is not None and hasattr(inst, "check_api_call_correctness"):
                    try:
                        is_strict = bool(inst.check_api_call_correctness(actual, gt_result))
                    except Exception:
                        is_strict = False
                else:
                    is_strict = (actual.get("output") == gt_result.get("output")) and (
                        actual.get("exception") == gt_result.get("exception")
                    )

                if is_strict:
                    found_strict = True
                    found_relaxed = True
                    matched_indices.add(idx)
                    break

                # Relaxed match: exact API succeeded with expected output & no exception
                if actual.get("exception") is None and actual.get("output") == gt_result.get("output"):
                    found_relaxed = True
                    matched_indices.add(idx)
                    break

            if found_strict:
                strict_matched += 1
            details.append({
                "expected_api": gt_name,
                "strict_match": found_strict,
                "output_match": found_relaxed,
            })

        all_strict = strict_matched == len(expected_calls)
        all_output = sum(1 for d in details if d["output_match"]) == len(expected_calls)
        return {
            "passed": all_strict or all_output,
            "strict_passed": all_strict,
            "matched": sum(1 for d in details if d["output_match"]),
            "expected": len(expected_calls),
            "details": details,
        }


def load_apibank_tasks(
    sample_dir: Path = SAMPLES_E2E_DIR,
    *,
    limit: int = 20,
) -> list[dict[str, Any]]:
    """Parse API-Bank `.jsonl` dialogues into runnable tasks with expected API call groundtruth."""
    if not sample_dir.is_dir():
        return []
    tasks: list[dict[str, Any]] = []
    for path in sorted(sample_dir.glob("*.jsonl"))[: max(1, int(limit))]:
        rows: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue

        context_lines: list[str] = []
        expected_calls: list[dict[str, Any]] = []
        for row in rows:
            role = str(row.get("role") or "")
            if role == "API":
                expected_calls.append({
                    "api_name": row.get("api_name"),
                    "param_dict": row.get("param_dict") or {},
                    "result": row.get("result") or {},
                })
            elif role in ("User", "AI"):
                # Only keep dialogue context prior to final tool execution answers.
                if not expected_calls:
                    context_lines.append(f"{role}: {row.get('text', '')}")

        if not expected_calls or not context_lines:
            continue

        # Ensure prerequisite APIs (e.g. GetUserToken) plus target APIs + distractors are available.
        required_apis = list(dict.fromkeys(c["api_name"] for c in expected_calls if c.get("api_name")))
        tasks.append({
            "task_id": path.stem,
            "prompt": "\n".join(context_lines),
            "expected_calls": expected_calls,
            "required_apis": required_apis,
        })
    return tasks
