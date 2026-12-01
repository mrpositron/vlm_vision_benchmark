from keypoints_2d.run_vlm import build_extra_body


def test_default_effort_sends_nothing():
    assert build_extra_body("default") is None
    assert build_extra_body("default", []) is None


def test_default_effort_with_ignore():
    assert build_extra_body("default", ["openinference"]) == {"provider": {"ignore": ["openinference"]}}


def test_effort_only():
    assert build_extra_body("high") == {"reasoning": {"effort": "high"}}


def test_effort_and_ignore():
    assert build_extra_body("low", ["a", "b"]) == {
        "reasoning": {"effort": "low"},
        "provider": {"ignore": ["a", "b"]},
    }
