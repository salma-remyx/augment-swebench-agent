"""LLM tool that locates candidate files for the agent to patch.

Adapted from "CodeGrep: An RL-Trained Retrieval Agent for LLM Coding Agents"
(arXiv:2608.05886). The paper's contribution is a dedicated retrieval step
that hands the *frozen* downstream coding agent a small set of candidate
files, cutting the rounds/tokens the agent burns on grep/glob/view_file while
exploring the repo. This tool delivers that result through the repo's standard
``LLMTool`` contract: the model calls it with the task description and gets
back a precision-filtered list of files to open first.

The ranking backend lives in :mod:`utils.repo_file_retriever` and defaults to
a parameter-free lexical scorer; point ``RETRIEVER_ENDPOINT`` at a served
retrieval model (e.g. CodeGrep on vLLM/SGLang) to A/B the learned retriever.
"""

import logging
import os
from pathlib import Path
from typing import Any, Optional

from utils.common import DialogMessages, LLMTool, ToolImplOutput
from utils.repo_file_retriever import RepoFileRetriever


class RepoFileRetrieverTool(LLMTool):
    name = "find_relevant_files"
    description = """\
Locate the files in the repository most relevant to a task or bug report.

Call this EARLY, before running broad grep/find/view_file sweeps. It returns a
short, confidence-ranked list of candidate files to open first, which cuts the
exploration rounds spent just finding where to patch. If it returns nothing
useful, fall back to bash grep.
"""
    input_schema = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "The task, bug report, or feature description to locate "
                    "files for. Use the key nouns (component, symbol, file type)."
                ),
            },
            "max_files": {
                "type": "integer",
                "description": "Maximum number of candidate files to return (default 10).",
                "default": 10,
            },
        },
        "required": ["query"],
    }

    def __init__(
        self,
        workspace_root: Path | str,
        endpoint: Optional[str] = None,
        logger: Optional[logging.Logger] = None,
    ):
        super().__init__()
        self.workspace_root = Path(workspace_root)
        endpoint = endpoint or os.environ.get("RETRIEVER_ENDPOINT") or None
        self.retriever = RepoFileRetriever(root=self.workspace_root, endpoint=endpoint)
        self.logger = logger

    def run_impl(
        self,
        tool_input: dict[str, Any],
        dialog_messages: Optional[DialogMessages] = None,
    ) -> ToolImplOutput:
        query = tool_input["query"]
        max_files = tool_input.get("max_files") or self.retriever.max_files
        self.retriever.max_files = int(max_files)

        results = self.retriever.retrieve(query)
        if self.logger:
            self.logger.info(
                f"find_relevant_files: {len(results)} candidates for query"
            )

        if not results:
            output = (
                "No files crossed the retrieval confidence threshold for your "
                "query. Fall back to bash grep/glob to locate the relevant code."
            )
            return ToolImplOutput(
                tool_output=output,
                tool_result_message="No candidate files found",
                auxiliary_data={
                    "query": query,
                    "endpoint": self.retriever.endpoint,
                },
            )

        lines = [
            f"{len(results)} candidate file(s) ranked by relevance to your query "
            "(precision-filtered; open these before broad grep sweeps):"
        ]
        for idx, (rel, score) in enumerate(results, 1):
            lines.append(f"{idx}. {rel} (score: {score:.2f})")
        lines.append("\nIf the right file isn't here, fall back to bash grep/find.")
        return ToolImplOutput(
            tool_output="\n".join(lines),
            tool_result_message=f"Found {len(results)} candidate files",
            auxiliary_data={
                "query": query,
                "files": [r[0] for r in results],
                "endpoint": self.retriever.endpoint,
            },
        )

    def get_tool_start_message(self, tool_input: dict[str, Any]) -> str:
        return f"Locating relevant files for: {tool_input['query']}"
