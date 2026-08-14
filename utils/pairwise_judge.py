"""Binary pairwise judge with knockout-tournament aggregation for best-of-N.

Adapted from "PairJudge RM: Perform Best-of-N Sampling with Knockout
Tournament" (arXiv:2501.13007), Mode 2. The paper replaces the absolute
scores of a traditional reward model -- which it shows are arbitrary and
inconsistent -- with a *binary pairwise* judge: the judge sees two candidate
solutions together, verifies both step by step, and emits a Correct/Incorrect
judgement per candidate. Correctness is then resolved by a knockout
tournament that eliminates wrong candidates iteratively rather than by
aggregating per-candidate scores.

Kept at full fidelity from the paper:

  * Binary pairwise judgement -- no numeric reward scale at any point; a
    candidate is Correct or Incorrect, never "74/100".
  * Simultaneous cross-validation -- both candidates are verified in the SAME
    judgement call, so each verification is evidence for the other.
  * Knockout tournament with early termination (paper Algorithm 1) --
    candidates are grouped into teams, paired across teams, and the loser of
    each match is eliminated; the tournament stops as soon as the survivors
    converge to a single team or a single candidate, so wrong answers are
    eliminated without comparing all O(N^2) pairs.

Substituted with target-native components (Mode 2):

  * PairJudge RM itself is an SFT model trained on PairJudge-432K. This repo
    is inference-only and has no training path, so the judge is the repo's
    existing Anthropic client driven by a zero-shot prompt in
    ``prompts.pairwise_judge_prompt`` -- the same substitution the repo
    already makes for its LLM-as-a-Verifier selector.
  * The paper groups candidates into teams by their final math answer. Code
    diffs have no single final answer, so a team is defined by diff equality:
    identical candidates trivially agree and are never judged against each
    other (matching the paper's rule that members of a team share an answer).
    Pass ``team_of`` to override this with a project-specific equivalence.

``select`` exposes the same ``(instruction, candidates) -> selected index``
contract as the existing selectors, so it drops in as an alternative
selection strategy at the ensembler's selector seam.
"""

import random
import re
from typing import Callable, Optional

from prompts.pairwise_judge_prompt import build_pairwise_judge_prompt
from utils.llm_client import LLMClient, TextPrompt, get_client

MAX_TOKENS = 4096

_WIN_RE = re.compile(
    r"<resp_a_judge>\s*(Correct|Incorrect)\s*</resp_a_judge>.*"
    r"<resp_b_judge>\s*(Correct|Incorrect)\s*</resp_b_judge>",
    re.DOTALL | re.IGNORECASE,
)


def judge_pair(
    problem: str,
    solution_a: str,
    solution_b: str,
    client: LLMClient,
) -> tuple[bool, bool]:
    """Binary correctness ``(a_correct, b_correct)`` for one directed pair.

    Both candidates are judged simultaneously in a single call (simultaneous
    cross-validation). An unparseable response -- no Correct/Incorrect tag for
    a slot -- is treated as a double loss, the same outcome the judge assigns
    when it finds both candidates incorrect, so a degenerate call never lets a
    candidate advance on evidence it does not have.
    """
    prompt = build_pairwise_judge_prompt(problem, solution_a, solution_b)
    messages = [[TextPrompt(text=prompt)]]
    response, _metadata = client.generate(
        messages=messages,  # type: ignore
        max_tokens=MAX_TOKENS,
        temperature=0.0,
    )
    first = response[0]
    text = (
        first.text if hasattr(first, "text") else str(first)  # pyright: ignore[reportAttributeAccessIssue]
    )
    match = _WIN_RE.search(text)
    if not match:
        return False, False
    return (
        match.group(1).lower() == "correct",
        match.group(2).lower() == "correct",
    )


def knockout(
    n: int,
    judged: Callable[[int, int], tuple[bool, bool]],
    team_of: Optional[Callable[[int], int]] = None,
    rng: Optional[random.Random] = None,
) -> int:
    """Run the paper's knockout tournament and return the winning index.

    ``judged(a, b)`` returns the judge's binary correctness for the directed
    pair (a in slot A, b in slot B); ``team_of(i)`` groups candidates into
    teams (see the module docstring for the default identity grouping). Rounds
    pair candidates *across* teams whenever the pool holds more than one team;
    each match advances the winner, picks at random if the judge calls both
    correct, and eliminates both if it calls both incorrect. The tournament
    terminates early once the survivors share a team or a single candidate
    remains -- wrong answers are eliminated without paying for the O(N^2)
    comparisons a round-robin would need. An empty pool falls back to
    candidate 0 rather than returning an invalid index.
    """
    if n <= 1:
        return max(n - 1, 0)
    if rng is None:
        rng = random.Random(0)

    def team(i: int) -> int:
        return i if team_of is None else team_of(i)

    pool = list(range(n))
    while len(pool) > 1:
        if len({team(i) for i in pool}) == 1:
            break  # Survivors converged to one team: further matches cannot
            # eliminate anything, so the tournament terminates early.

        # Pair candidates across teams whenever possible (in-team matches
        # cannot change the surviving team, so they are skipped).
        rng.shuffle(pool)
        remaining = list(pool)
        pairs: list[tuple[int, int]] = []
        while len(remaining) > 1:
            a = remaining.pop()
            opponent = next(
                (j for j, x in enumerate(remaining) if team(x) != team(a)),
                None,
            )
            if opponent is None:
                # Only one team left in `remaining`: the rest advance without
                # a match.
                break
            b = remaining.pop(opponent)
            pairs.append((a, b))

        paired = {i for match in pairs for i in match}
        survivors = [i for i in pool if i not in paired]
        for a, b in pairs:
            a_correct, b_correct = judged(a, b)
            if a_correct and b_correct:
                survivors.append(rng.choice((a, b)))
            elif a_correct:
                survivors.append(a)
            elif b_correct:
                survivors.append(b)
            # Both judged incorrect: both are eliminated.

        if len(survivors) >= len(pool):
            break  # Degenerate round (every match was won by both sides and
            # nothing was eliminated): stop instead of looping forever.
        pool = survivors

    return pool[0] if pool else 0


def select(
    instruction: str,
    candidates: list[str],
    client: Optional[LLMClient] = None,
    team_of: Optional[Callable[[str], int]] = None,
    seed: int = 0,
) -> Optional[int]:
    """Select the best of N candidates by binary pairwise knockout.

    Returns the 0-based index of the tournament winner, or ``None`` if there
    are no candidates. Identical inputs with the same ``seed`` run the
    identical tournament. ``client`` defaults to the repo's Anthropic direct
    client (Claude Sonnet 4 by default), matching the ensembler's model
    convention. ``team_of`` maps a candidate diff to a team id; equal diffs
    form one team by default.
    """
    if not candidates:
        return None
    if len(candidates) == 1:
        return 0
    if client is None:
        client = get_client("anthropic-direct")

    if team_of is None:
        # Default teaming: equal diffs share a team, mirroring the paper's
        # grouping of candidates that reach the same final answer.
        team_ids: dict[str, int] = {}

        def team_of_diff(diff: str) -> int:
            if diff not in team_ids:
                team_ids[diff] = len(team_ids)
            return team_ids[diff]

        team_of = team_of_diff

    # Judge every directed pair at most once, whichever bracket round it
    # appears in.
    memo: dict[tuple[int, int], tuple[bool, bool]] = {}

    def judged(a: int, b: int) -> tuple[bool, bool]:
        if (a, b) not in memo:
            memo[(a, b)] = judge_pair(instruction, candidates[a], candidates[b], client)
        return memo[(a, b)]

    def candidate_team(i: int) -> int:
        assert team_of is not None
        return team_of(candidates[i])

    return knockout(
        len(candidates),
        judged,
        team_of=candidate_team,
        rng=random.Random(seed),
    )
