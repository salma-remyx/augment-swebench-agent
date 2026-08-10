"""Tests for the find_relevant_files retrieval tool.

These exercise the integration with the repo's existing tool framework:
``RepoFileRetrieverTool`` is driven through ``utils.common.LLMTool.run`` (the
shared, validated entry point every tool uses) and is confirmed to be wired
into ``Agent.tools``.
"""

import logging
from pathlib import Path
from unittest.mock import Mock, patch

from rich.console import Console

from tools.agent import Agent
from tools.repo_file_retriever_tool import RepoFileRetrieverTool
from utils.common import LLMTool, ToolImplOutput
from utils.workspace_manager import WorkspaceManager


def _make_workspace(tmp_path: Path) -> Path:
    """Seed a tiny repo: one relevant file and one decoy."""
    (tmp_path / "utils").mkdir()
    relevant = tmp_path / "utils" / "retriever.py"
    relevant.write_text(
        "class Retriever:\n"
        "    def retrieve(self, query):\n"
        "        # return candidate files for the patching agent\n"
        "        return []\n",
        encoding="utf-8",
    )
    (tmp_path / "marketing.md").write_text(
        "# Welcome\nUnrelated promotional copy with no signal words.\n",
        encoding="utf-8",
    )
    return tmp_path


def test_retriever_ranks_relevant_file_and_filters_decoy(tmp_path: Path) -> None:
    """The relevant file is returned; the decoy is dropped by the precision filter."""
    _make_workspace(tmp_path)

    tool = RepoFileRetrieverTool(workspace_root=tmp_path)
    # Driven through the shared LLMTool.run() pipeline (validate -> run_impl),
    # not run_impl directly -- this is the path the agent uses.
    output = tool.run({"query": "retriever candidate files"})

    assert "utils/retriever.py" in output
    assert "marketing.md" not in output


def test_tool_is_an_llmtool_with_expected_schema() -> None:
    """The new tool plugs into the existing tool registry contract."""
    assert issubclass(RepoFileRetrieverTool, LLMTool)
    tool = RepoFileRetrieverTool(workspace_root=".")
    assert tool.name == "find_relevant_files"
    assert "query" in tool.input_schema["required"]
    # get_tool_param() is the shared method the agent uses to advertise tools
    # to the model -- confirm it surfaces our schema.
    param = tool.get_tool_param()
    assert param.name == "find_relevant_files"
    assert "query" in param.input_schema["required"]


def test_empty_result_when_nothing_matches(tmp_path: Path) -> None:
    """Per the precision-threshold insight, no match -> empty, not noise."""
    tool = RepoFileRetrieverTool(workspace_root=tmp_path)
    output = tool.run({"query": "definitely_no_such_symbol_xyz"})
    assert "No files crossed" in output


class _StubBash(LLMTool):
    """Stand-in for the bash tool so Agent construction spawns no shell."""

    name = "bash"
    description = "stub"
    input_schema = {"type": "object", "properties": {}}

    def run_impl(self, tool_input: dict, dialog_messages=None) -> ToolImplOutput:
        return ToolImplOutput("stub", "stub")


def test_agent_registers_find_relevant_files(tmp_path: Path) -> None:
    """The call-site edit wires the retriever into the agent's tool list."""
    _make_workspace(tmp_path)
    with patch("tools.agent.create_bash_tool", return_value=_StubBash()):
        agent = Agent(
            client=Mock(),
            workspace_manager=WorkspaceManager(root=tmp_path),
            console=Console(quiet=True),
            logger_for_agent_logs=logging.getLogger("test_retriever"),
            ask_user_permission=False,
        )
    tool_names = [t.name for t in agent.tools]
    assert "find_relevant_files" in tool_names

    # The registered tool is functional on the agent's workspace.
    retriever = next(t for t in agent.tools if t.name == "find_relevant_files")
    assert isinstance(retriever, RepoFileRetrieverTool)
    assert "utils/retriever.py" in retriever.run({"query": "retriever"})
