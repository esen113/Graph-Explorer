import os
os.environ["TOT_SKIP_DOWNLOAD"] = "1"
from tot.utils.utils_branch import build_branch_gen_prompt
from types import SimpleNamespace


def test_branch_prompt_has_four_json():
    stage = SimpleNamespace(
        static_backbone="CTX",
        stage_hint="",
        milestone=None,
        past_fail_specs=set(),
    )
    prompt = build_branch_gen_prompt(stage, ctx_chars=32)
    assert prompt.count("{") >= 4
    assert "_latest_obs" in prompt

