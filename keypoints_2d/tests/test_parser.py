import json

import numpy as np

from keypoints_2d.coco import KEYPOINT_NAMES
from keypoints_2d.prompt import build_prompt, parse_response, response_format


def full_dict():
    return {n: [float(i), float(i + 100)] for i, n in enumerate(KEYPOINT_NAMES)}


def test_plain_json():
    arr, err = parse_response(json.dumps({"keypoints": full_dict()}))
    assert err is None
    assert arr[3].tolist() == [3.0, 103.0]
    assert not np.isnan(arr).any()


def test_fenced_with_prose_and_think():
    text = "<think>{not json}</think>Sure! Here you go:\n```json\n" + json.dumps({"keypoints": full_dict()}) + "\n```\nDone."
    arr, err = parse_response(text)
    assert err is None
    assert arr[16].tolist() == [16.0, 116.0]


def test_nulls_and_partial():
    d = full_dict()
    d["nose"] = None
    del d["left_ear"]
    arr, err = parse_response(json.dumps({"keypoints": d}))
    assert err is None
    assert np.isnan(arr[0]).all() and np.isnan(arr[3]).all()
    assert arr[1].tolist() == [1.0, 101.0]


def test_alternate_shapes():
    # top-level dict, odd key styles, x/y objects, extra visibility value
    d = {"Left Eye": {"x": 5, "y": 6}, "right-eye": [7, 8, 2], "nose": ["1", "2"]}
    arr, err = parse_response(json.dumps(d))
    assert err is None
    assert arr[1].tolist() == [5, 6] and arr[2].tolist() == [7, 8] and arr[0].tolist() == [1, 2]
    # list in COCO order
    arr, err = parse_response(json.dumps({"keypoints": [[i, i] for i in range(17)]}))
    assert err is None and arr[10].tolist() == [10, 10]


def test_malformed():
    for text in ["", "I cannot help with that.", "{\"keypoints\": {\"nose\": [1, 2]", "{\"foo\": 1}"]:
        arr, err = parse_response(text)
        assert err is not None
        assert np.isnan(arr).all()


def test_prompt_and_schema():
    p = build_prompt(512, 1024)
    assert "512 x 1024" in p and "PERSON's own left" in p
    for n in KEYPOINT_NAMES:
        assert n in p
    schema = response_format()["json_schema"]["schema"]["properties"]["keypoints"]
    assert schema["required"] == KEYPOINT_NAMES
