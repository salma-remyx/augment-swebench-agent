"""Pairwise binary-judgement prompt used by ``utils.pairwise_judge``.

Adapted from the PairJudge RM prompt (Table 4 of "PairJudge RM: Perform
Best-of-N Sampling with Knockout Tournament", arXiv:2501.13007). The paper's
template verifies two responses to a math question step by step and emits a
binary Correct/Incorrect judgement per response -- no numeric score. The step
skeleton is preserved verbatim in spirit (answer extraction first, then
evidence-gathering verification, then a tagged conclusion), with the math
domain swapped for candidate code changes to a software task.
"""

RESULT_TAGS = ("resp_a_judge", "resp_b_judge")


def build_pairwise_judge_prompt(problem: str, solution_a: str, solution_b: str) -> str:
    """Build a prompt that judges TWO candidates for binary correctness.

    The judge sees ``solution_a`` in slot A and ``solution_b`` in slot B (a
    *directed* comparison) and emits one Correct/Incorrect judgement per
    candidate. There is no guarantee that either candidate is correct: both may
    be correct or both incorrect.
    """
    return f"""\
You are an expert evaluator of candidate solutions to a software task. Evaluate
the correctness of two candidate solutions (Solution A and Solution B) to the
given task.

<instruction>
{problem}
</instruction>

<solution_A>
{solution_a}
</solution_A>

<solution_B>
{solution_b}
</solution_B>

Follow these steps exactly:

Step 0. Answer extraction. Identify what each candidate solution changes and
what behavior it produces. If the two candidates produce different behavior,
at most one of them can correctly resolve the task.

Step 1. Step-by-step verification. For each candidate separately, check whether
the change is mathematically and logically consistent with the task: does it
modify the code path responsible for the requested behavior, is the control
flow sound, are the APIs used correctly, are edge cases handled? Concluding
that a step is incorrect before gathering all evidence is strictly forbidden;
re-derive the relevant logic and compare the candidates to spot discrepancies.

Step 2. Final conclusion. Judge each candidate as Correct or Incorrect.

Respond ONLY with one judge tag per candidate and nothing else:

<resp_a_judge>Correct or Incorrect</resp_a_judge>
<resp_b_judge>Correct or Incorrect</resp_b_judge>
"""
