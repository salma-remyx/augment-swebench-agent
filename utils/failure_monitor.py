"""Deterministic, training-free monitor for mid-episode agent failures.

Adapted from "Real-Time Detection and Repair of LLM Agent Failures"
(arXiv:2608.02464). That paper pairs a *trained* echo-state-network monitor
(ESN ensemble + CUSUM alarms, fit to a per-deployment healthy-run null) with
two *training-free* layers: deterministic verification of a run's stated
results, and live rollback / re-run repair of flagged episodes.

This repo is inference-only: there is no training pipeline and no corpus of
healthy runs to fit a healthy null, so the trained monitor does not apply
(Mode 2 substitution). What ports cleanly onto the agent turn loop is the
training-free *detection* layer -- observable per-turn telemetry -- realized
here as two parameter-free checks:

  * **looping** -- the agent repeats the exact same tool call several turns
    in a row (the paper's "they loop" failure mode).
  * **tool-error cascade** -- tool results are themselves errors for several
    turns in a row (the paper's "cascade tool errors" failure mode).

Each check is deterministic and carries no per-deployment calibration, so it
inherits the paper's appeal: detection at microsecond cost with no learned
false-alarm rate. The repair layer is realized at the call site
(:meth:`tools.agent.Agent.run_impl`) as an *early-abort* of the flagged
rollout, returning control to the caller so a best-of-N ensembler reclaims the
candidate budget rather than spending the whole horizon on a doomed sample --
the paper's rollback / re-run, adapted to an inference-only setting.

Intentionally out of scope:

  * the trained ESN + CUSUM monitor (no training pipeline / healthy null), and
  * the paper's task-specific "deterministic verification" that recomputes a
    run's stated totals from its tool results -- that does not map onto a
    general agent turn loop without per-task logic, and this repo already runs
    the test suite through the bash tool to ground its final answer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Optional


# Tool-level error markers. The agent's tool dispatch (``LLMTool.run``) returns
# only the tool's output *string*; the structured success flag a tool attaches
# in ``auxiliary_data`` is not surfaced at the call site, so the cascade check
# reads the output string for unambiguous tool-failure phrases. These are the
# phrases the bundled tools themselves emit when the *tool* fails (as opposed
# to a command the tool ran reporting its own errors), which keeps the check
# conservative and close to zero false alarms on healthy turns.
TOOL_ERROR_MARKERS: tuple[str, ...] = (
    "Command not executed",
    "Command timed out",
    "Error executing command",
)


@dataclass(frozen=True)
class FailureFlag:
    """A detected failure signature on a single rollout.

    Attributes:
        kind: Short identifier of the failure mode (``"looping"`` or
            ``"tool_error_cascade"``).
        message: Human-readable detail, for logging.
        turn: 0-based index of the turn on which the flag fired.
    """

    kind: str
    message: str
    turn: int


class FailureMonitor:
    """Observe one agent turn at a time and flag a doomed rollout.

    The monitor is stateful across the turns of a single rollout; construct a
    fresh instance per ``run_impl`` call (the call site does this). Both checks
    are deterministic and parameter-light by design -- they approximate the
    paper's telemetry monitor without a learned healthy null.

    Args:
        loop_threshold: Abort once the same tool call (same tool and identical
            input) repeats this many turns in a row.
        error_streak_threshold: Abort once tool results are themselves errors
            for this many turns in a row.
        tool_error_markers: Output substrings that indicate a tool-level error
            (used by the cascade check).
    """

    def __init__(
        self,
        *,
        loop_threshold: int = 3,
        error_streak_threshold: int = 3,
        tool_error_markers: tuple[str, ...] = TOOL_ERROR_MARKERS,
    ) -> None:
        self.loop_threshold = loop_threshold
        self.error_streak_threshold = error_streak_threshold
        self.tool_error_markers = tool_error_markers

        self._turn = 0
        self._last_signature: Optional[str] = None
        self._repeat_count = 0
        self._error_streak = 0

    def observe(
        self,
        tool_name: str,
        tool_input: Any,
        tool_result: Any,
    ) -> Optional[FailureFlag]:
        """Record one turn of telemetry; return a flag if the rollout is doomed.

        Args:
            tool_name: Name of the tool the agent called this turn.
            tool_input: The input the agent passed to the tool.
            tool_result: The tool's output string (as returned by
                ``LLMTool.run``).

        Returns:
            A :class:`FailureFlag` describing the detected failure mode, or
            ``None`` if the turn looks healthy.
        """
        signature = self._signature(tool_name, tool_input)

        if signature == self._last_signature:
            self._repeat_count += 1
        else:
            self._repeat_count = 1
        self._last_signature = signature

        if self._is_tool_error(tool_result):
            self._error_streak += 1
        else:
            self._error_streak = 0

        turn = self._turn
        self._turn += 1

        if self._repeat_count >= self.loop_threshold:
            return FailureFlag(
                kind="looping",
                message=(
                    f"tool {tool_name!r} called with identical input "
                    f"{self._repeat_count} turns in a row"
                ),
                turn=turn,
            )
        if self._error_streak >= self.error_streak_threshold:
            return FailureFlag(
                kind="tool_error_cascade",
                message=(
                    f"{self._error_streak} consecutive tool errors "
                    f"from tool {tool_name!r}"
                ),
                turn=turn,
            )
        return None

    @staticmethod
    def _signature(tool_name: str, tool_input: Any) -> str:
        """Stable signature for a tool call: tool name + normalized input."""
        return f"{tool_name}:{_canonicalize(tool_input)}"

    def _is_tool_error(self, tool_result: Any) -> bool:
        """Heuristic: does this tool result look like a tool-level failure?

        Only matches phrases the bundled tools emit when the tool itself fails,
        not errors that a command the tool ran may print.
        """
        if not isinstance(tool_result, str):
            return False
        return any(marker in tool_result for marker in self.tool_error_markers)


def _canonicalize(value: Any) -> str:
    """Render a tool input into a stable, comparison-ready string."""
    try:
        return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        # Fall back to repr so two structurally-equal inputs still compare
        # equal even if they contain values json.dumps chokes on.
        return repr(value)
