import json
import re
from dataclasses import dataclass, field

# Each constant below is the instruction for one field. A photo that needs
# several fields gets them in a single request. Bump prompt_version on a
# feature when its text changes so only that field is asked again.

CAPTION_KEY = "caption"

AESTHETIC_PROMPT = """\
How aesthetically pleasing is this photo?

Judge the composition, the lighting, the color, and the subject. Do not judge who the people are, and do not invent a story.

The aesthetic value is an object. score is a number from 1 to 10. 1 is a poor snapshot and 10 is a photograph you would print. reason is one sentence explaining the score."""

TECHNICAL_PROMPT = """\
How good is the technical quality of this photo?

Judge blur, exposure, and noise. Ignore whether the moment is interesting and ignore who the people are.

The technical value is an object. score is a number from 1 to 10. 1 is unusably blurry, badly exposed, or very noisy. 10 is sharp, well exposed, and clean. reason is one sentence naming the main technical fault or strength."""

KEEPER_PROMPT = """\
Is this a meaningful moment worth revisiting, or a utilitarian shot?

A keeper is a moment a person would want to see again: an event, a face they love, a place that mattered. A utilitarian shot is a receipt, a parking spot, a whiteboard, a screenshot, or something kept only to remember a fact.

The keeper value is an object. score is a number from 1 to 10. 1 is purely utilitarian. 10 is a moment worth revisiting. reason is one sentence."""

CAPTURE_PROMPT = """\
What kind of captured information is this, if it is not an ordinary photograph?

The capture value is an object. category is one of: screenshot, receipt, document, whiteboard, meme, none.
Use none for ordinary photographs of people, places, food, and events.
Use screenshot for a photo of a screen or a screen grab. Use receipt for a receipt or ticket. Use document for a page of text or a form. Use whiteboard for a whiteboard or handwritten notes on a board. Use meme for an image whose point is a joke or overlay text."""

PEOPLE_PROMPT = """\
Who is in the photo, and what is the mood?

The people value is an object.
count is one of: none, solo, couple, group. couple means two people. group means three or more.
pose is one of: candid, posed, mixed, none. Use none when count is none. posed means they are arranged for the camera. candid means they are not.
energy is one of: calm, lively, intense."""

SCENE_PROMPT = """\
What kind of scene is this?

The scene value is an object. category is one of: food, nature, city, travel, pets, events, other.
Pick the single best fit. Use pets when an animal is the subject. Use events for parties, ceremonies, and games. Use other when none of the rest fits."""

# Not sent to a model. Recomputed when aesthetic, technical, or people change.
WALLPAPER_RULE = """\
Derived, no vision prompt. A photo is wallpaper-worthy when its aesthetic score is at least 8, its technical score is at least 7, and the people count is none."""

VISION_PREAMBLE = """\
Look at this photo and reply with one JSON object and nothing else. No markdown."""

WALLPAPER_AESTHETIC_MIN = 8
WALLPAPER_TECHNICAL_MIN = 7
CAPTURE_HIDDEN = frozenset({"screenshot", "receipt", "document", "whiteboard", "meme"})


@dataclass(frozen=True)
class Feature:
    """One judgment stored as its own row.

    score_type is number, category, boolean, or record. Adding a feature
    adds rows for that name. It does not add a column.
    """

    name: str
    title: str
    label: str
    prompt: str
    prompt_version: str
    score_type: str
    score_min: float = 1
    score_max: float = 10
    sort: str | None = None
    categories: tuple = ()
    fields: tuple = ()
    derived: bool = False
    flagged_only: bool = False
    sort_by: str | None = None

    def model_id(self, vision_model: str) -> str:
        if self.derived:
            return f"derived#{self.name}@{self.prompt_version}"
        return f"{vision_model}#{self.name}@{self.prompt_version}"

    def as_public(self) -> dict:
        return {
            "name": self.name,
            "title": self.title,
            "label": self.label,
            "score_type": self.score_type,
            "min": self.score_min,
            "max": self.score_max,
            "sort": self.sort,
            "categories": list(self.categories),
            "flagged_only": self.flagged_only,
            "derived": self.derived,
        }


AESTHETIC = Feature(
    name="aesthetic",
    title="Most aesthetic",
    label="Aesthetic",
    prompt=AESTHETIC_PROMPT,
    prompt_version="2",
    score_type="number",
    score_min=1,
    score_max=10,
    sort="desc",
)

TECHNICAL = Feature(
    name="technical",
    title="Technical",
    label="Technical",
    prompt=TECHNICAL_PROMPT,
    prompt_version="1",
    score_type="number",
    score_min=1,
    score_max=10,
    sort="asc",
)

KEEPER = Feature(
    name="keeper",
    title="Keepers",
    label="Keeper",
    prompt=KEEPER_PROMPT,
    prompt_version="1",
    score_type="number",
    score_min=1,
    score_max=10,
    sort="desc",
)

CAPTURE = Feature(
    name="capture",
    title="Screenshots & docs",
    label="Capture",
    prompt=CAPTURE_PROMPT,
    prompt_version="1",
    score_type="category",
    categories=("screenshot", "receipt", "document", "whiteboard", "meme", "none"),
    flagged_only=True,
)

PEOPLE = Feature(
    name="people",
    title="People & vibe",
    label="People",
    prompt=PEOPLE_PROMPT,
    prompt_version="1",
    score_type="record",
    categories=("none", "solo", "couple", "group"),
    fields=(
        ("count", ("none", "solo", "couple", "group")),
        ("pose", ("candid", "posed", "mixed", "none")),
        ("energy", ("calm", "lively", "intense")),
    ),
)

SCENE = Feature(
    name="scene",
    title="Scenes",
    label="Scene",
    prompt=SCENE_PROMPT,
    prompt_version="1",
    score_type="category",
    categories=("food", "nature", "city", "travel", "pets", "events", "other"),
)

WALLPAPER = Feature(
    name="wallpaper",
    title="Wallpapers",
    label="Wallpaper",
    prompt=WALLPAPER_RULE,
    prompt_version="1",
    score_type="boolean",
    derived=True,
    flagged_only=True,
    sort="desc",
    sort_by="aesthetic",
)

FEATURES = (AESTHETIC, TECHNICAL, KEEPER, CAPTURE, PEOPLE, SCENE, WALLPAPER)

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)
_WALLPAPER_INPUTS = ("aesthetic", "technical", "people")


class FeatureError(Exception):
    """The model answered, but a field could not be read."""


@dataclass
class VisionParse:
    caption: str | None = None
    values: dict = field(default_factory=dict)
    errors: dict = field(default_factory=dict)


def by_name(name: str) -> Feature | None:
    for feature in FEATURES:
        if feature.name == name:
            return feature
    return None


def vision_features() -> list[Feature]:
    return [feature for feature in FEATURES if not feature.derived]


def due_features(stored_models: dict, vision_model: str) -> list[Feature]:
    """Vision features missing for this photo, or stored under an older prompt."""
    due = []
    for feature in FEATURES:
        if feature.derived:
            continue
        if stored_models.get(feature.name) != feature.model_id(vision_model):
            due.append(feature)
    return due


def due_derived(stored_models: dict, vision_model: str) -> list[Feature]:
    """Derived features whose inputs are current and whose own rule id is not."""
    due = []
    for feature in FEATURES:
        if not feature.derived:
            continue
        if not _derived_inputs_ready(stored_models, vision_model, feature):
            continue
        if stored_models.get(feature.name) != feature.model_id(vision_model):
            due.append(feature)
    return due


def _derived_inputs_ready(stored_models: dict, vision_model: str, feature: Feature) -> bool:
    if feature.name != "wallpaper":
        return False
    for name in _WALLPAPER_INPUTS:
        needed = by_name(name)
        if stored_models.get(name) != needed.model_id(vision_model):
            return False
    return True


def build_vision_prompt(*, include_caption: bool, features: list[Feature], caption_prompt: str = "") -> str:
    """One request. Only the caption and features passed in are asked for."""
    chunks = [VISION_PREAMBLE.strip()]
    keys = []
    if include_caption:
        chunks.append("caption:\n" + caption_prompt.strip())
        keys.append("caption")
    for feature in features:
        if feature.derived or not feature.prompt:
            continue
        chunks.append(f"{feature.name}:\n{feature.prompt.strip()}")
        keys.append(feature.name)
    chunks.append(
        "The JSON object must use these keys and no others: " + ", ".join(keys) + "."
    )
    return "\n\n".join(chunks)


def _loads(text: str):
    flat = text.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    try:
        return json.loads(flat)
    except json.JSONDecodeError:
        cleaned = re.sub(r",\s*([}\]])", r"\1", flat)
        return json.loads(cleaned)


def _extract_object(text: str) -> dict:
    raw_text = _FENCE.sub("", (text or "").strip()).strip()
    try:
        data = _loads(raw_text)
    except json.JSONDecodeError:
        start = raw_text.find("{")
        end = raw_text.rfind("}")
        if start == -1 or end <= start:
            raise FeatureError("no JSON object in the vision response")
        try:
            data = _loads(raw_text[start:end + 1])
        except json.JSONDecodeError as exc:
            raise FeatureError(f"could not parse vision JSON: {exc}") from None
    if isinstance(data, list):
        data = next((item for item in data if isinstance(item, dict)), None)
    if not isinstance(data, dict):
        raise FeatureError("vision JSON was not an object")
    return data


def _clean_reason(reason) -> str:
    if not isinstance(reason, str):
        return ""
    reason = " ".join(reason.split())
    if len(reason) > 240:
        reason = reason[:240].rstrip()
    return reason


def _parse_number(value, feature: Feature) -> dict:
    if isinstance(value, dict):
        raw_score = value.get("score", value.get("rating"))
        reason = value.get("reason", value.get("because", value.get("explanation", "")))
    else:
        raw_score = value
        reason = ""
    if isinstance(raw_score, str):
        raw_score = raw_score.strip().rstrip(".")
    try:
        score = float(raw_score)
    except (TypeError, ValueError):
        raise FeatureError("score was not a number") from None
    if score != score:
        raise FeatureError("score was not a number")
    score = min(feature.score_max, max(feature.score_min, score))
    return {"score": round(score, 1), "reason": _clean_reason(reason)}


def _parse_category(value, feature: Feature) -> dict:
    if isinstance(value, dict):
        raw = value.get("category", value.get("value", value.get("label")))
    else:
        raw = value
    if not isinstance(raw, str):
        raise FeatureError("category was not text")
    category = raw.strip().lower().replace("-", " ").replace("_", " ")
    category = " ".join(category.split())
    allowed = {item.lower(): item for item in feature.categories}
    if category not in allowed:
        raise FeatureError(f"category {category!r} is not one of {', '.join(feature.categories)}")
    return {"category": allowed[category]}


def _as_bool(raw) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and raw in (0, 1):
        return bool(raw)
    if isinstance(raw, str):
        text = raw.strip().lower()
        if text in ("true", "yes", "1"):
            return True
        if text in ("false", "no", "0"):
            return False
    raise FeatureError("flag was not true or false")


def _parse_boolean(value, feature: Feature) -> dict:
    if isinstance(value, dict):
        raw = value.get("flag", value.get("value", value.get("worthy")))
        reason = value.get("reason", "")
    else:
        raw = value
        reason = ""
    return {"flag": _as_bool(raw), "reason": _clean_reason(reason)}


def _parse_record(value, feature: Feature) -> dict:
    if not isinstance(value, dict):
        raise FeatureError("record was not an object")
    parsed = {}
    for name, allowed in feature.fields:
        raw = value.get(name)
        if not isinstance(raw, str):
            raise FeatureError(f"{name} was not text")
        token = raw.strip().lower()
        choices = {item.lower(): item for item in allowed}
        if token not in choices:
            raise FeatureError(f"{name} {token!r} is not one of {', '.join(allowed)}")
        parsed[name] = choices[token]
    return parsed


def parse_feature_value(value, feature: Feature) -> dict:
    if feature.score_type == "number":
        return _parse_number(value, feature)
    if feature.score_type == "category":
        return _parse_category(value, feature)
    if feature.score_type == "boolean":
        return _parse_boolean(value, feature)
    if feature.score_type == "record":
        return _parse_record(value, feature)
    raise FeatureError(f"unknown score type {feature.score_type}")


def parse_score_response(text: str, feature: Feature) -> tuple[float, str]:
    """Read one numeric feature. Accepts a bare object or a full vision object."""
    if feature.score_type != "number":
        raise FeatureError(f"{feature.name} is not a numeric feature")
    data = _extract_object(text)
    value = data.get(feature.name, data)
    parsed = _parse_number(value, feature)
    return parsed["score"], parsed["reason"]


def parse_vision_response(text: str, *, include_caption: bool, features: list[Feature]) -> VisionParse:
    """Parse a combined reply. A bad field is recorded and the rest are kept."""
    if not (text or "").strip():
        errors = {feature.name: "empty caption" for feature in features}
        if include_caption:
            errors["caption"] = "empty caption"
        return VisionParse(caption=None, values={}, errors=errors)
    try:
        data = _extract_object(text)
    except FeatureError as exc:
        errors = {feature.name: str(exc) for feature in features}
        if include_caption:
            errors["caption"] = "empty caption" if not (text or "").strip() else str(exc)
        return VisionParse(caption=None, values={}, errors=errors)
    parsed = VisionParse()
    if include_caption:
        raw_caption = data.get("caption", data.get("description"))
        if isinstance(raw_caption, str) and raw_caption.strip():
            parsed.caption = raw_caption.strip()
        else:
            parsed.errors["caption"] = "empty caption"
    for feature in features:
        if feature.derived:
            continue
        if feature.name not in data:
            parsed.errors[feature.name] = "missing"
            continue
        try:
            parsed.values[feature.name] = parse_feature_value(data[feature.name], feature)
        except FeatureError as exc:
            parsed.errors[feature.name] = str(exc)
    return parsed


def derive_wallpaper(stored: dict) -> dict | None:
    """Return a boolean payload, or None when aesthetic, technical, or people is missing."""
    aesthetic = stored.get("aesthetic") or {}
    technical = stored.get("technical") or {}
    people = stored.get("people") or {}
    if aesthetic.get("score") is None or technical.get("score") is None:
        return None
    detail = people.get("detail") or {}
    if isinstance(detail, str):
        try:
            detail = json.loads(detail)
        except json.JSONDecodeError:
            detail = {}
    count = detail.get("count")
    if not count:
        return None
    worthy = (
        aesthetic["score"] >= WALLPAPER_AESTHETIC_MIN
        and technical["score"] >= WALLPAPER_TECHNICAL_MIN
        and count == "none"
    )
    reason = (
        f"Aesthetic {aesthetic['score']}, technical {technical['score']}, people {count}."
    )
    return {"flag": worthy, "reason": reason}


def is_hidden_capture(features: dict) -> bool:
    capture = (features or {}).get("capture") or {}
    return capture.get("category") in CAPTURE_HIDDEN
