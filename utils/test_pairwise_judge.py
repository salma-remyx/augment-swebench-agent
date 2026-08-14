"""Tests for the PairJudge RM binary judge + knockout selector and its
ensembler wiring.

These tests import the (non-new) call-site module ``majority_vote_ensembler``
and the (non-new) ``utils.llm_client`` to build an injected fake client, then
exercise the pairwise-judge knockout wiring end-to-end without making real
API calls.
"""

import re

import majority_vote_ensembler
from utils.llm_client import LLMClient, TextResult
from utils.pairwise_judge import judge_pair, knockout, select

_A_RE = re.compile(r"<solution_A>(.*?)</solution_A>", re.DOTALL)
_B_RE = re.compile(r"<solution_B>(.*?)</solution_B>", re.DOTALL)


class _FakeJudgeClient(LLMClient):
    """Judges each slot Correct/Incorrect from the candidate content.

    The prompt shows solution A and solution B; a slot is judged Correct when
    its candidate contains "good" and Incorrect otherwise, and the response
    carries a ``<resp_a_judge>``/``<resp_b_judge>`` tag pair.
    """

    def __init__(self):
        self.calls = 0

    def generate(self, messages, max_tokens, **kwargs):  # type: ignore[no-untyped-def]
        self.calls += 1
        prompt = messages[0][0].text
        slot_a = _A_RE.search(prompt).group(1)  # type: ignore[union-attr]
        slot_b = _B_RE.search(prompt).group(1)  # type: ignore[union-attr]
        body = (
            f"<resp_a_judge>{'Correct' if 'good' in slot_a else 'Incorrect'}"
            f"</resp_a_judge>\n"
            f"<resp_b_judge>{'Correct' if 'good' in slot_b else 'Incorrect'}"
            f"</resp_b_judge>"
        )
        return [TextResult(text=body)], {}


class _GarbageClient(LLMClient):
    """Returns an unparseable response."""

    def generate(self, messages, max_tokens, **kwargs):  # type: ignore[no-untyped-def]
        return [TextResult(text="I cannot judge these.")], {}


class _TiedJudge:
    """Judge every pair Correct/Correct (the paper's both-correct rule)."""

    def __call__(self, a, b):  # type: ignore[no-untyped-def]
        return True, True


def _make_problem(diffs: list[str], eval_success: list[bool]) -> dict:
    return {
        "id": "test-problem",
        "instruction": "Fix the bug",
        "diffs": diffs,
        "eval_outcomes": [{"is_success": s} for s in eval_success],
    }


class TestJudgePair:
    def test_judges_binary_correctness_for_both_slots(self):
        client = _FakeJudgeClient()
        assert judge_pair("instruction", "good fix", "broken fix", client) == (
            True,
            False,
        )
        assert client.calls == 1  # Both candidates judged in a single call.

    def test_unparseable_response_is_a_double_loss(self):
        client = _GarbageClient()
        assert judge_pair("instruction", "good fix", "other fix", client) == (
            False,
            False,
        )


class TestKnockout:
    def test_eliminated_losers_never_win(self):
        # Candidate 2 beats every opponent; the tournament must converge on
        # it regardless of seeding.
        def judged(a, b):  # type: ignore[no-untyped-def]
            return (a == 2, b == 2)

        assert knockout(4, judged) == 2

    def test_both_incorrect_eliminates_the_pair(self):
        def judged(a, b):  # type: ignore[no-untyped-def]
            return (False, False)

        # Every match is a double elimination; the winner is only whatever
        # never got paired, and the tournament must terminate rather than
        # loop. With an odd pool one candidate gets a bye each round.
        winner = knockout(3, judged)
        assert 0 <= winner < 3

    def test_terminates_early_when_one_team_remains(self):
        # Teams 0,0,1: one cross-team match resolves the pool, and the
        # in-team pair is never judged.
        calls = []

        def judged(a, b):  # type: ignore[no-untyped-def]
            calls.append((a, b))
            return (a in (0, 1), b in (0, 1))

        teams = [0, 0, 1]
        assert knockout(3, judged, team_of=lambda i: teams[i]) in (0, 1)
        assert len(calls) == 1  # The two team-0 candidates never face off.

    def test_degenerate_all_correct_round_terminates(self):
        # The judge calls every pair Correct/Correct, so no round eliminates
        # anything; the tournament must stop instead of looping forever.
        assert 0 <= knockout(4, _TiedJudge()) < 4

    def test_uses_fewer_calls_than_round_robin(self):
        # O(N) matches rather than the C(N, 2) of a full round robin.
        calls = []

        def judged(a, b):  # type: ignore[no-untyped-def]
            calls.append((a, b))
            return (a == 0, b == 0)

        assert knockout(8, judged) == 0
        assert len(calls) <= 8


class TestSelect:
    def test_select_picks_best_candidate(self):
        client = _FakeJudgeClient()
        diffs = ["@@ good fix @@\n+return x", "@@ broken fix @@\n+return 1/0"]
        assert select("instruction", diffs, client=client) == 0

    def test_select_single_candidate_makes_no_calls(self):
        client = _FakeJudgeClient()
        assert select("instruction", ["only"], client=client) == 0
        assert client.calls == 0

    def test_select_empty_returns_none(self):
        client = _FakeJudgeClient()
        assert select("instruction", [], client=client) is None

    def test_select_identical_diffs_share_a_team(self):
        # Two identical broken candidates form one team and are never judged
        # against each other; each round runs one cross-team match, so the
        # broken team is eliminated in two calls (not the three a round
        # robin would need).
        client = _FakeJudgeClient()
        diffs = ["@@ broken fix @@", "@@ broken fix @@", "@@ good fix @@"]
        assert select("instruction", diffs, client=client) == 2
        assert client.calls == 2


class TestEnsemblerWiring:
    def test_process_problem_wires_pairwise_judge_selector(self):
        # Exercises the call-site edit in majority_vote_ensembler via the real
        # pairwise-judge path with an injected (non-new) client.
        client = _FakeJudgeClient()
        diffs = ["@@ broken fix @@\n+raise", "@@ good fix @@\n+pass"]
        problem = _make_problem(diffs, eval_success=[False, True])

        def selector(instruction, candidates):  # type: ignore[no-untyped-def]
            return select(instruction, candidates, client=client)

        result = majority_vote_ensembler.process_problem(
            problem, 0, 1, selector=selector
        )
        assert result["selected_diff_index"] == 1
        assert result["selected_diff"] == diffs[1]
        assert result["is_eval_success"] is True
        # The single-shot majority-vote response is empty on the selector path.
        assert result["response"] == ""
