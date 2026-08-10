"""Repository file retrieval engine.

Capability: given a natural-language task or bug report, return a small,
precision-filtered set of candidate files the downstream coding agent should
look at first. This is a target-native stand-in for an RL-trained retrieval
agent: it keeps the *result* (ranked candidate files handed to the patching
agent so it spends fewer rounds on grep/glob/view_file) while substituting a
parameter-free lexical scorer for the learned retriever.

Adapted from "CodeGrep: An RL-Trained Retrieval Agent for LLM Coding Agents"
(arXiv:2608.05886). The paper's central empirical finding is a *precision
threshold*: a retriever only reduces the downstream agent's rollout cost once
its candidate-file precision clears the mid-0.4s (BM25 @ 0.375 degrades the
agent, Jina @ 0.445 is neutral, CodeGrep @ 0.677 helps). We encode that
finding directly: low-confidence candidates are dropped rather than dumped
into the agent's context, because polluting context with wrong files is the
exact failure mode the threshold describes.

The learned retriever can be swapped in unchanged by pointing ``endpoint`` at
a vLLM/SGLang-served retrieval model (the I/O contract -- query in, ranked
relative paths out -- is identical); without an endpoint the lexical scorer
runs with zero extra infrastructure so the maintainer can A/B the model later.
"""

import json
import os
import re
from pathlib import Path
from typing import Optional
from urllib import error as urllib_error
from urllib.request import Request, urlopen

# Tokens that carry no file-locating signal.
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "have",
        "has",
        "are",
        "was",
        "were",
        "but",
        "not",
        "you",
        "your",
        "our",
        "out",
        "all",
        "any",
        "can",
        "will",
        "should",
        "would",
        "could",
        "about",
        "what",
        "when",
        "where",
        "which",
        "how",
        "who",
        "them",
        "then",
        "than",
        "there",
        "their",
        "they",
        "some",
        "such",
        "very",
        "also",
        "been",
    }
)

# Extensions worth indexing. Broad on purpose: "the file to patch" may be
# source, config, or docs.
_INDEXED_SUFFIXES = frozenset(
    {
        ".py",
        ".pyi",
        ".js",
        ".jsx",
        ".ts",
        ".tsx",
        ".mjs",
        ".cjs",
        ".java",
        ".kt",
        ".scala",
        ".c",
        ".h",
        ".cc",
        ".cpp",
        ".hpp",
        ".cxx",
        ".rs",
        ".go",
        ".rb",
        ".php",
        ".cs",
        ".swift",
        ".m",
        ".mm",
        ".sh",
        ".bash",
        ".zsh",
        ".sql",
        ".md",
        ".rst",
        ".txt",
        ".yaml",
        ".yml",
        ".toml",
        ".json",
        ".cfg",
        ".ini",
        ".conf",
        ".html",
        ".css",
        ".scss",
        ".vue",
        ".svelte",
    }
)

# Directories that never contain the file being patched.
_SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "__pycache__",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        ".pyright",
        "dist",
        "build",
        "target",
        "out",
        "bin",
        "obj",
        ".venv",
        "venv",
        "env",
        ".tox",
        ".eggs",
        ".next",
        ".nuxt",
        "vendor",
        "Pods",
        ".gradle",
    }
)

_MAX_CONTENT_BYTES = 16_384  # index the first ~16KB of each file
_MAX_FILE_BYTES = 1_048_576  # skip files larger than 1MB (likely generated/data)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    """Lowercase, alphanumeric tokenize; drop stopwords and very short tokens."""
    tokens = _TOKEN_RE.findall(text.lower())
    return [t for t in tokens if len(t) >= 3 and t not in _STOPWORDS]


def _query_terms(query: str) -> list[str]:
    """Distinct, order-preserving query terms."""
    seen: set[str] = set()
    terms: list[str] = []
    for tok in _tokenize(query):
        if tok not in seen:
            seen.add(tok)
            terms.append(tok)
    return terms


class RepoFileRetriever:
    """Rank repository files against a query and return precision-filtered candidates.

    Args:
        root: Repository root to search.
        endpoint: Optional URL of a served retrieval model (e.g. a vLLM/SGLang
            endpoint hosting CodeGrep). When set, candidates come from that
            model; when unset, the built-in lexical scorer is used.
        max_files: Cap on candidates returned. The precision-threshold finding
            argues for keeping this small.
        min_score: Candidates below this normalized score are dropped. Encodes
            the precision threshold: a few confident hits beat many low-signal
            files dumped into the agent's context.
        read_timeout: Seconds to wait for the endpoint, if used.
    """

    def __init__(
        self,
        root: Path | str,
        endpoint: Optional[str] = None,
        max_files: int = 10,
        min_score: float = 0.15,
        read_timeout: float = 10.0,
    ):
        self.root = Path(root)
        env_endpoint = os.environ.get("RETRIEVER_ENDPOINT") or None
        self.endpoint = endpoint or env_endpoint
        self.max_files = max_files
        self.min_score = min_score
        self.read_timeout = read_timeout

    # --- candidate enumeration --------------------------------------------

    def _candidate_files(self) -> list[Path]:
        """Walk the repo and return indexable files under ``root``."""
        out: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(self.root):
            # prune in place so os.walk doesn't descend into junk
            dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
            for name in filenames:
                if Path(name).suffix.lower() not in _INDEXED_SUFFIXES:
                    continue
                full = Path(dirpath) / name
                try:
                    if full.stat().st_size > _MAX_FILE_BYTES:
                        continue
                except OSError:
                    continue
                out.append(full)
        return out

    # --- lexical scoring ---------------------------------------------------

    @staticmethod
    def _read_head(path: Path) -> str:
        try:
            with open(path, "r", errors="ignore") as fh:
                return fh.read(_MAX_CONTENT_BYTES)
        except OSError:
            return ""

    def _score(self, path: Path, terms: list[str]) -> float:
        """Normalized score in [0, 1]: weighted path + content term coverage."""
        if not terms:
            return 0.0
        rel = path.relative_to(self.root).as_posix().lower()
        # the path is the highest-precision cue for "which file to patch"
        path_blob = rel.replace("/", " ").replace("_", " ").replace("-", " ")
        path_hits = sum(1 for t in terms if t in path_blob or t in rel)
        content = self._read_head(path).lower()
        content_hits = sum(1 for t in terms if t in content)
        weighted = 0.6 * path_hits + 0.4 * content_hits
        return weighted / len(terms)

    def _lex_retrieve(self, terms: list[str]) -> list[tuple[str, float]]:
        scored = [
            (path.relative_to(self.root).as_posix(), self._score(path, terms))
            for path in self._candidate_files()
        ]
        scored = [(p, s) for p, s in scored if s >= self.min_score]
        scored.sort(key=lambda ps: ps[1], reverse=True)
        return scored[: self.max_files]

    # --- endpoint backend --------------------------------------------------

    def _endpoint_retrieve(
        self, query: str, terms: list[str]
    ) -> list[tuple[str, float]]:
        """Ask a served retrieval model for ranked candidates.

        Minimal contract: POST {query, files:[relpaths]}, receive
        {files:[relpath, ...]} in ranked order. Falls back to the lexical
        scorer on any error so the tool degrades gracefully.
        """
        candidates = [
            p.relative_to(self.root).as_posix() for p in self._candidate_files()
        ]
        payload = json.dumps({"query": query, "files": candidates}).encode("utf-8")
        url = self.endpoint or ""
        req = Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(req, timeout=self.read_timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except (urllib_error.URLError, OSError, ValueError):
            return self._lex_retrieve(terms)

        ranked = body.get("files", []) if isinstance(body, dict) else []
        denom = max(len(ranked), 1)
        results: list[tuple[str, float]] = []
        for idx, rel in enumerate(ranked):
            if not isinstance(rel, str):
                continue
            conf = max(0.0, 1.0 - idx * (1.0 / denom))
            results.append((rel, conf))
        return results[: self.max_files]

    # --- public API --------------------------------------------------------

    def retrieve(self, query: str) -> list[tuple[str, float]]:
        """Return ``(relative_path, score)`` candidates for ``query``.

        Empty results are meaningful, not a bug: per the precision-threshold
        finding, returning nothing (and letting the agent grep) is better than
        returning low-confidence files that mislead it.
        """
        terms = _query_terms(query)
        if not terms:
            return []
        if self.endpoint:
            return self._endpoint_retrieve(query, terms)
        return self._lex_retrieve(terms)
