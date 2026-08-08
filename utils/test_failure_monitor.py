"""Tests for the deterministic agent failure monitor and its run_impl wiring.

The unit tests exercise ``utils.failure_monitor`` directly. The integration
tests import the (non-new) call-site module ``tools.agent`` and the (non-new)
``utils.llm_client`` / ``utils.common`` to build an injected fake client, then
drive ``Agent.run_impl`` end-to-end (no real API calls, no shell) to prove the
monitor hook early-aborts a doomed rollout while leaving a healthy rollout
alone.
"""

import logging
from pathlib import Path
from typing import Any, Optional

import pytest
from rich.console import Console

import tools.agent as agent_module
from tools.agent import Agent
from utils.common import DialogMessages, LLMTool, ToolImplOutput
from utils.failure_monitor import (
    TOOL_ERROR_MARKERS,
    FailureMonitor,
)
from utils.llm_client import LLMClient, TextResult, ToolCall
from utils.workspace_manager import WorkspaceManager


# --------------------------------------------------------------------------- #
# Monitor unit tests
# --------------------------------------------------------------------------- #


class TestFailureMonitorLooping:
    def test_flags_when_same_call_repeats(self):
        monitor = FailureMonitor(loop_threshold=3)
        assert monitor.observe("bash", {"command": "ls"}, "out") is None
        assert monitor.observe("bash", {"command": "ls"}, "out") is None
        flag = monitor.observe("bash", {"command": "ls"}, "out")
        assert flag is not None
        assert flag.kind == "looping"
        assert flag.turn == 2

    def test_reset_by_a_different_call(self):
        monitor = FailureMonitor(loop_threshold=3)
        monitor.observe("bash", {"command": "ls"}, "out")
        monitor.observe("bash", {"command": "ls"}, "out")
        # A different call breaks the streak.
        monitor.observe("bash", {"command": "pwd"}, "out")
        assert monitor.observe("bash", {"command": "ls"}, "out") is None

    def test_input_key_order_does_not_mask_the_loop(self):
        # Dict key order must not let a structurally-identical repeat slip by.
        monitor = FailureMonitor(loop_threshold=2)
        assert monitor.observe("bash", {"a": 1, "b": 2}, "out") is None
        flag = monitor.observe("bash", {"b": 2, "a": 1}, "out")
        assert flag is not None and flag.kind == "looping"


class TestFailureMonitorErrorCascade:
    def test_flags_consecutive_tool_errors(self):
        monitor = FailureMonitor(error_streak_threshold=3)
        # Distinct inputs each turn so looping cannot fire; only the cascade.
        assert (
            monitor.observe("bash", {"command": "ls1"}, "Error executing command: boom")
            is None
        )
        assert (
            monitor.observe(
                "bash", {"command": "ls2"}, "Command timed out. Please try again."
            )
            is None
        )
        flag = monitor.observe(
            "bash", {"command": "ls3"}, "Command not executed due to banned string"
        )
        assert flag is not None
        assert flag.kind == "tool_error_cascade"

    def test_command_output_traceback_is_not_a_tool_error(self):
        # A successful tool run whose *command* printed a traceback must not
        # count as a tool-level error.
        monitor = FailureMonitor(error_streak_threshold=3)
        noisy = (
            "Traceback (most recent call last):\n  AssertionError\nFAILED tests/x.py"
        )
        for i in range(4):
            assert monitor.observe("bash", {"command": f"pytest {i}"}, noisy) is None

    def test_custom_markers_are_respected(self):
        monitor = FailureMonitor(error_streak_threshold=2, tool_error_markers=("nope",))
        monitor.observe("t", {"x": 1}, "nope")
        flag = monitor.observe("t", {"x": 2}, "nope")
        assert flag is not None and flag.kind == "tool_error_cascade"


class TestFailureMonitorHealthy:
    def test_progressing_turns_never_flag(self):
        monitor = FailureMonitor()
        for i in range(6):
            assert monitor.observe("bash", {"command": f"step {i}"}, f"out {i}") is None

    def test_non_string_result_is_not_an_error(self):
        monitor = FailureMonitor(error_streak_threshold=2)
        monitor.observe("t", {"x": 1}, None)  # type: ignore[arg-type]
        assert monitor.observe("t", {"x": 2}, None) is None  # type: ignore[arg-type]

    def test_default_markers_module_level(self):
        # The conservative default marker set is exposed and non-empty.
        assert "Error executing command" in TOOL_ERROR_MARKERS
        assert TOOL_ERROR_MARKERS


# --------------------------------------------------------------------------- #
# Integration: drives Agent.run_impl via injected fakes (no API, no shell)
# --------------------------------------------------------------------------- #


class _StubBashTool(LLMTool):
    """Cheap stand-in swapped in for the shell-spawning bash tool at construction."""

    name = "stub_bash"
    description = "stub"
    input_schema = {"type": "object", "properties": {}}

    def run_impl(
        self,
        tool_input: dict[str, Any],
        dialog_messages: Optional[DialogMessages] = None,
    ) -> ToolImplOutput:
        return ToolImplOutput("stub", "stub")


class _EchoTool(LLMTool):
    """Deterministic tool the fake clients drive; never errors."""

    name = "echo"
    description = "echo"
    input_schema = {
        "type": "object",
        "properties": {"msg": {"type": "string"}},
        "required": ["msg"],
    }

    def run_impl(
        self,
        tool_input: dict[str, Any],
        dialog_messages: Optional[DialogMessages] = None,
    ) -> ToolImplOutput:
        return ToolImplOutput(f"echo:{tool_input['msg']}", "echoed")


def _build_agent(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    client: LLMClient,
    max_turns: int = 10,
) -> Agent:
    # Avoid spawning a real bash shell during Agent construction; the toolset is
    # replaced below regardless.
    monkeypatch.setattr(agent_module, "create_bash_tool", lambda **_kw: _StubBashTool())

    agent = Agent(
        client=client,
        workspace_manager=WorkspaceManager(Path(tmp_path)),
        console=Console(quiet=True),
        logger_for_agent_logs=logging.getLogger("test_failure_monitor"),
        max_output_tokens_per_turn=128,
        max_turns=max_turns,
        use_prompt_budgeting=False,
    )
    # Drive only the echo + complete tools so the loop is fully controlled.
    agent.tools = [_EchoTool(), agent.complete_tool]
    return agent


class _LoopingClient(LLMClient):
    """Always requests the same tool with identical input -> a doomed rollout."""

    def __init__(self) -> None:
        self.generate_calls = 0

    def generate(self, messages, max_tokens, **kwargs):  # type: ignore[no-untyped-def]
        self.generate_calls += 1
        return [
            TextResult(text="retrying"),
            ToolCall(
                tool_call_id=f"call_{self.generate_calls}",
                tool_name="echo",
                tool_input={"msg": "hi"},
            ),
        ], {}


class _ProgressingClient(LLMClient):
    """Makes distinct progress each turn, then completes."""

    def __init__(self) -> None:
        self.generate_calls = 0
        self.plan: list[list[Any]] = [
            [TextResult(text="step"), ToolCall("1", "echo", {"msg": "a"})],
            [TextResult(text="step"), ToolCall("2", "echo", {"msg": "b"})],
            [TextResult(text="step"), ToolCall("3", "echo", {"msg": "c"})],
            [
                TextResult(text="done"),
                ToolCall("4", "complete", {"answer": "all done"}),
            ],
        ]

    def generate(self, messages, max_tokens, **kwargs):  # type: ignore[no-untyped-def]
        blocks = self.plan[self.generate_calls]
        self.generate_calls += 1
        return list(blocks), {}


class TestRunImplWiring:
    def test_aborts_looping_rollout_early(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        client = _LoopingClient()
        agent = _build_agent(monkeypatch, tmp_path, client, max_turns=10)

        result = agent.run_agent(instruction="do something")

        # Looping threshold is 3: the rollout aborts on the third identical call
        # rather than spinning for all 10 turns.
        assert client.generate_calls == 3
        assert "looping" in result
        assert "aborted" in result.lower()

    def test_does_not_abort_progressing_rollout(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        client = _ProgressingClient()
        agent = _build_agent(monkeypatch, tmp_path, client, max_turns=10)

        result = agent.run_agent(instruction="do something")

        # A healthy, progressing rollout reaches the complete tool untouched.
        assert "aborted" not in result.lower()
        assert result == "all done"
        assert client.generate_calls == 4
