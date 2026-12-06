"""Hybrid retrieval (field-weighted BM25 + TF-IDF Cosine + RRF + usage utility) and Python AST repo map."""

from __future__ import annotations

import ast
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")
_WORD_RE = re.compile(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]+")

_STOP_WORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "when", "only", "use", "used",
    "help", "make", "please", "want", "need", "about", "what", "which", "how",
    "请帮", "帮我", "做一", "一次", "一下", "这个", "那个", "一个", "用户", "问题", "回答", "生成", "使用", "需要",
    "的", "了", "和", "是", "在", "把", "帮", "请", "我", "你", "他", "这", "那",
}


def tokenize_mixed(text: str) -> list[str]:
    """Tokenize mixed English identifiers (camelCase/snake_case) and CJK unigrams+bigrams."""
    raw = str(text or "").replace("_", " ").replace("-", " ").replace("/", " ")
    tokens: list[str] = []
    for chunk in _WORD_RE.findall(raw):
        if re.match(r"^[a-zA-Z0-9]+$", chunk):
            parts = _CAMEL_SPLIT_RE.split(chunk)
            lowered_full = chunk.lower()
            if len(lowered_full) > 1 and lowered_full not in _STOP_WORDS:
                tokens.append(lowered_full)
                if len(lowered_full) > 3 and lowered_full.endswith("s"):
                    tokens.append(lowered_full[:-1])
            for p in parts:
                lp = p.lower()
                if len(lp) > 1 and lp not in _STOP_WORDS and lp != lowered_full:
                    tokens.append(lp)
        else:
            # CJK segment: emit bigrams and unigrams so partial overlaps don't match stop chars.
            if len(chunk) >= 2:
                for i in range(len(chunk) - 1):
                    bg = chunk[i : i + 2]
                    if bg not in _STOP_WORDS:
                        tokens.append(bg)
            for ch in chunk:
                if ch not in _STOP_WORDS:
                    tokens.append(ch)
    return tokens


@dataclass
class RetrievalDocument:
    doc_id: str
    title: str
    meta_text: str
    body_text: str
    payload: Any
    utility_factor: float = 1.0


class HybridRetriever:
    """Reciprocal Rank Fusion over field-weighted BM25 and TF-IDF Cosine similarity."""

    def __init__(self, docs: list[RetrievalDocument]):
        self.docs = docs
        self._bm25_terms: list[list[str]] = []
        self._tfidf_vecs: list[dict[str, float]] = []
        self._df: Counter[str] = Counter()
        self._idf: dict[str, float] = {}
        self._avg_len: float = 1.0
        self._build_index()

    def _build_index(self) -> None:
        if not self.docs:
            return
        raw_docs: list[list[str]] = []
        for doc in self.docs:
            title_t = tokenize_mixed(doc.title)
            meta_t = tokenize_mixed(doc.meta_text)
            body_t = tokenize_mixed(doc.body_text)
            terms = (title_t * 3) + (meta_t * 2) + body_t
            raw_docs.append(terms)
            self._df.update(set(terms))

        self._bm25_terms = raw_docs
        n = len(self.docs)
        self._avg_len = max(1.0, sum(len(t) for t in raw_docs) / max(1, n))

        for term, df in self._df.items():
            self._idf[term] = math.log(1.0 + (n - df + 0.5) / (df + 0.5))

        for terms in raw_docs:
            counts = Counter(terms)
            vec: dict[str, float] = {}
            norm_sq = 0.0
            for term, tf in counts.items():
                w = (1.0 + math.log(tf)) * self._idf.get(term, 1.0)
                vec[term] = w
                norm_sq += w * w
            norm = math.sqrt(norm_sq) or 1.0
            self._tfidf_vecs.append({k: v / norm for k, v in vec.items()})

    def search(self, query: str, *, limit: int = 5, min_score: float = 0.05) -> list[dict[str, Any]]:
        q_terms = tokenize_mixed(query)
        q_set = set(q_terms)
        if not q_set or not self.docs:
            return []

        q_lower = str(query or "").lower()
        n = len(self.docs)
        k1 = 1.4
        b = 0.75

        # Query normalized TF-IDF vector
        q_counts = Counter(q_terms)
        q_vec: dict[str, float] = {}
        q_norm_sq = 0.0
        for term, tf in q_counts.items():
            if term not in self._idf:
                continue
            w = (1.0 + math.log(tf)) * self._idf[term]
            q_vec[term] = w
            q_norm_sq += w * w
        q_norm = math.sqrt(q_norm_sq) or 1.0
        q_vec = {k: v / q_norm for k, v in q_vec.items()}

        bm25_scores: list[tuple[int, float]] = []
        cos_scores: list[tuple[int, float]] = []

        for idx, doc in enumerate(self.docs):
            terms = self._bm25_terms[idx]
            if not terms:
                continue
            counts = Counter(terms)
            overlap = q_set & set(counts)
            if not overlap:
                continue

            doc_len = max(1, len(terms))
            bm25 = 0.0
            for t in overlap:
                tf = counts[t]
                idf = self._idf.get(t, 0.5)
                denom = tf + k1 * (1.0 - b + b * doc_len / self._avg_len)
                bm25 += idf * (tf * (k1 + 1.0)) / max(denom, 1e-4)
            bm25_norm = min(1.0, bm25 / max(3.0, len(q_set) * 1.2))
            if doc.title and doc.title.lower() in q_lower:
                bm25_norm = min(1.0, bm25_norm + 0.20)
            bm25_scores.append((idx, bm25_norm))

            d_vec = self._tfidf_vecs[idx]
            cos = sum(q_vec[t] * d_vec.get(t, 0.0) for t in q_vec)
            cos_scores.append((idx, cos))

        if not bm25_scores:
            return []

        bm25_scores.sort(key=lambda item: item[1], reverse=True)
        cos_scores.sort(key=lambda item: item[1], reverse=True)

        bm25_rank = {idx: rank + 1 for rank, (idx, _) in enumerate(bm25_scores)}
        cos_rank = {idx: rank + 1 for rank, (idx, _) in enumerate(cos_scores)}
        bm25_map = dict(bm25_scores)
        cos_map = dict(cos_scores)

        rrf_k = 20.0
        fused: list[dict[str, Any]] = []
        max_possible_rrf = (1.0 / (rrf_k + 1.0)) * 2.0
        for idx in bm25_map:
            r_bm25 = bm25_rank.get(idx, n + 10)
            r_cos = cos_rank.get(idx, n + 10)
            rrf = (1.0 / (rrf_k + r_bm25)) + (1.0 / (rrf_k + r_cos))
            # Combine normalized RRF with direct lexical/cosine strength and utility penalty.
            lexical = 0.55 * bm25_map[idx] + 0.45 * cos_map.get(idx, 0.0)
            raw_score = (0.55 * lexical + 0.45 * (rrf / max_possible_rrf)) * self.docs[idx].utility_factor
            score = min(1.0, max(0.0, raw_score))
            if score < float(min_score):
                continue
            fused.append(
                {
                    "doc": self.docs[idx],
                    "score": round(score, 4),
                    "bm25": round(bm25_map[idx], 4),
                    "cosine": round(cos_map.get(idx, 0.0), 4),
                }
            )

        fused.sort(key=lambda item: item["score"], reverse=True)
        return fused[: max(1, int(limit or 1))]


def build_repo_symbol_map(root_dir: Path | str, *, max_files: int = 80, max_lines: int = 180) -> str:
    """Build a compact AST symbol map (classes, functions, line numbers) for Python repositories."""
    root = Path(root_dir).resolve()
    if not root.is_dir():
        return ""

    entries: list[str] = []
    py_files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames
            if not d.startswith(".") and d not in {"node_modules", "__pycache__", "venv", ".venv", "data"}
        )
        for fn in sorted(filenames):
            if fn.endswith(".py"):
                py_files.append(Path(dirpath) / fn)
                if len(py_files) >= max_files:
                    break
        if len(py_files) >= max_files:
            break

    for path in py_files:
        try:
            source = path.read_text(encoding="utf-8", errors="replace")
            tree = ast.parse(source)
        except Exception:
            continue

        rel = str(path.relative_to(root))
        symbols: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                methods = [
                    f"{m.name}()"
                    for m in node.body
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and not m.name.startswith("__")
                ][:6]
                method_str = f" [{', '.join(methods)}]" if methods else ""
                symbols.append(f"class {node.name} (L{node.lineno}){method_str}")
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not node.name.startswith("_") or node.name in {"__init__"}:
                    symbols.append(f"def {node.name}() (L{node.lineno})")
        if symbols:
            entries.append(f"- {rel}: " + "; ".join(symbols[:10]))
            if len(entries) >= max_lines:
                break

    return "\n".join(entries)
