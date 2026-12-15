import pytest

import features
from features import AESTHETIC, AESTHETIC_PROMPT, FeatureError, due_features, parse_score_response


def test_registry_exposes_the_aesthetic_prompt():
    names = [item.name for item in features.FEATURES]
    assert names == [
        "aesthetic", "technical", "keeper", "capture", "people", "scene", "wallpaper",
    ]
    assert AESTHETIC.prompt is AESTHETIC_PROMPT
    assert AESTHETIC_PROMPT.startswith("How aesthetically pleasing is this photo?")
    assert AESTHETIC.score_type == "number"
    assert features.TECHNICAL.sort == "asc"
    assert features.CAPTURE.score_type == "category"
    assert features.CAPTURE.flagged_only is True
    assert features.PEOPLE.score_type == "record"
    assert features.SCENE.categories[0] == "food"
    assert features.WALLPAPER.derived is True
    assert features.WALLPAPER.score_type == "boolean"
    assert AESTHETIC.model_id("gemma3:4b") == "gemma3:4b#aesthetic@2"
    assert features.WALLPAPER.model_id("gemma3:4b") == "derived#wallpaper@1"
    assert features.by_name("missing") is None


def test_due_features_follows_the_stored_model_id():
    assert "aesthetic" in [item.name for item in due_features({}, "gemma3:4b")]
    assert "wallpaper" not in [item.name for item in due_features({}, "gemma3:4b")]
    current = {item.name: item.model_id("gemma3:4b") for item in features.vision_features()}
    assert due_features(current, "gemma3:4b") == []
    assert [item.name for item in due_features(current, "gemma3:12b")] == [
        item.name for item in features.vision_features()
    ]
    assert features.due_derived(current, "gemma3:4b") == [features.WALLPAPER]
    assert features.due_derived({}, "gemma3:4b") == []


def test_parse_score_accepts_fences_prose_and_clamps():
    score, reason = parse_score_response(
        '```json\n{"score": 8, "reason": "Soft side light."}\n```',
        AESTHETIC,
    )
    assert score == 8
    assert reason == "Soft side light."

    score, reason = parse_score_response(
        'Here you go:\n{"score": "9.5", "reason": "A clear subject."}\nDone.',
        AESTHETIC,
    )
    assert score == 9.5
    assert reason == "A clear subject."

    score, reason = parse_score_response(
        '{"rating": 12, "explanation": "Too high."}',
        AESTHETIC,
    )
    assert score == 10
    assert reason == "Too high."

    score, _reason = parse_score_response('[{"score": 0, "reason": "low"}]', AESTHETIC)
    assert score == 1

    score, reason = parse_score_response(
        '{"score": 6, "reason": "Line   breaks\nshould collapse."}',
        AESTHETIC,
    )
    assert score == 6
    assert reason == "Line breaks should collapse."


def test_parse_score_rejects_unusable_replies():
    with pytest.raises(FeatureError, match="no JSON"):
        parse_score_response("I would say it is pretty good.", AESTHETIC)
    with pytest.raises(FeatureError, match="not a number"):
        parse_score_response('{"score": "high", "reason": "nice"}', AESTHETIC)
    with pytest.raises(FeatureError, match="not an object"):
        parse_score_response("[1, 2, 3]", AESTHETIC)


def test_one_reply_keeps_good_fields_when_one_field_is_bad():
    from captioner import CAPTION_PROMPT
    from features import parse_vision_response, vision_features

    raw = """```json
    {"caption": "A dog on a beach.",
     "aesthetic": {"score": 8, "reason": "Clear subject."},
     "technical": {"score": "soft"},
     "capture": {"category": "Screenshot"},
     "people": {"count": "none", "pose": "none", "energy": "calm"},
     "scene": {"category": "nature"}}
    ```"""
    parsed = parse_vision_response(
        raw, include_caption=True, features=vision_features(),
    )
    assert parsed.caption == "A dog on a beach."
    assert parsed.values["aesthetic"]["score"] == 8
    assert parsed.values["capture"]["category"] == "screenshot"
    assert parsed.values["people"]["count"] == "none"
    assert parsed.values["scene"]["category"] == "nature"
    assert "technical" in parsed.errors
    assert "keeper" in parsed.errors
    prompt = features.build_vision_prompt(
        include_caption=False,
        features=[features.SCENE],
        caption_prompt=CAPTION_PROMPT,
    )
    assert features.SCENE_PROMPT.strip() in prompt
    assert "Describe this photo so it can be found later" not in prompt


def test_wallpaper_rule_needs_no_people_and_high_scores():
    assert features.derive_wallpaper({}) is None
    stored = {
        "aesthetic": {"score": 9},
        "technical": {"score": 8},
        "people": {"detail": {"count": "none"}},
    }
    worthy = features.derive_wallpaper(stored)
    assert worthy["flag"] is True
    stored["people"] = {"detail": {"count": "solo"}}
    assert features.derive_wallpaper(stored)["flag"] is False
    stored["people"] = {"detail": {"count": "none"}}
    stored["technical"] = {"score": 4}
    assert features.derive_wallpaper(stored)["flag"] is False