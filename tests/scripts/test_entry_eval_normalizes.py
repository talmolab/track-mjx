"""The high-level entries evaluate the policy on normalized observations.

Training feeds the policy observations passed through the running normalizer
(``rollout.py``). ``run_eval_rollout_envzero`` only does the same when it is
given ``normalizer_params``; without it the policy sees raw observations and
the eval metrics do not measure the trained policy. The call sits inside each
entry's eval callback, so it is checked from the source.
"""

import ast

import pytest

from tests.scripts._entries import ENTRIES, SCRIPTS_DIR


def _eval_rollout_calls(entry: str) -> list[ast.Call]:
    tree = ast.parse((SCRIPTS_DIR / ENTRIES[entry][0]).read_text())
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "run_eval_rollout_envzero"
    ]


@pytest.mark.parametrize("entry", ["kl_anchor", "highlvl"])
def test_eval_rollout_gets_the_training_normalizer(entry):
    calls = _eval_rollout_calls(entry)
    assert calls, f"{entry}: no run_eval_rollout_envzero call found"
    for call in calls:
        keywords = {kw.arg: ast.unparse(kw.value) for kw in call.keywords}
        assert keywords.get("normalizer_params") == "state.normalizer_params", (
            f"{entry} line {call.lineno}: the eval rollout must be passed "
            "normalizer_params=state.normalizer_params"
        )
