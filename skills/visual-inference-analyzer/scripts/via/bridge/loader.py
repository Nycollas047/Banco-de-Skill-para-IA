"""Load the SceneLang copy shipped with the skill, and read scene, box and report files."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any

from via.core import ValidationError

VENDOR_DIR = Path(__file__).resolve().parents[2] / "vendor"
MAX_TEXT_BYTES = 1_000_000


def vendored_record() -> dict[str, Any]:
    record = VENDOR_DIR / "VENDORED.json"
    if not record.is_file():  # pip install of VIA alone: whatever SceneLang is installed
        return {"commit": "installed"}
    return json.loads(record.read_text(encoding="utf-8"))


def scenelang(name: str) -> Any:
    """Import ``scenelang.<name>`` from the copy inside the skill."""
    if VENDOR_DIR.is_dir() and str(VENDOR_DIR) not in sys.path:
        sys.path.insert(0, str(VENDOR_DIR))
    try:
        module = importlib.import_module(f"scenelang.{name}" if name else "scenelang")
    except ImportError as exc:
        missing = getattr(exc, "name", None) or "a module"
        package = {"yaml": "PyYAML", "scenelang": "git+https://github.com/Nycollas047/scenelang-linguagem-de-cena-"}.get(missing, missing)
        raise ValidationError("missing_dependency", f"The scene tools need {missing}: pip install {package}.") from exc
    return module


def read_text(path: Path, what: str) -> str:
    if not path.is_file():
        raise ValidationError("file_not_found", f"{what} not found: {path}")
    if path.stat().st_size > MAX_TEXT_BYTES:
        raise ValidationError("file_too_big", f"{what} is larger than {MAX_TEXT_BYTES} bytes: {path.name}")
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValidationError("bad_file", f"{what} is not UTF-8 text: {path.name}") from exc


def load_scene(path: Path) -> tuple[Any, list[dict[str, Any]]]:
    """A valid scene and its warnings; every error at once otherwise."""
    validate = scenelang("validate")
    text = read_text(path, "Scene file")
    diagnostics, scene, _ = validate.load_text(text, base_dir=path.resolve().parent)
    errors = [d.to_dict() for d in diagnostics if d.level == "error"]
    if scene is None or errors:
        first = errors[0] if errors else {"path": "$", "message": "invalid scene"}
        raise ValidationError(
            "invalid_scene",
            f"{path.name} has {len(errors) or 1} error(s). First: {first['path']}: {first['message']}",
            {"errors": errors},
        )
    return scene, [d.to_dict() for d in diagnostics]


def load_boxes(path: Path, scene: Any) -> dict[str, list[float] | None]:
    """``{id: [x, y, w, h]}`` in fractions 0..1; null means the entity is not in the picture."""
    try:
        data = json.loads(read_text(path, "Boxes file"))
    except json.JSONDecodeError as exc:
        raise ValidationError("bad_boxes", f"{path.name} is not valid JSON: {exc.msg}.") from exc
    if isinstance(data, dict) and isinstance(data.get("boxes"), dict):
        data = data["boxes"]
    if not isinstance(data, dict) or not data:
        raise ValidationError("bad_boxes", "The boxes file is a JSON map: {\"entity_id\": [x, y, width, height] or null}.")
    known = {e.id for e in scene.entities}
    unknown = sorted(set(data) - known)
    if unknown:
        raise ValidationError("bad_boxes", f"Unknown entity id(s): {', '.join(unknown)}. The scene has: {', '.join(sorted(known))}.")
    for key, box in data.items():
        if box is None:
            continue
        ok = (isinstance(box, list) and len(box) == 4
              and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in box))
        if ok:
            x, y, w, h = box
            ok = 0 <= x < 1 and 0 <= y < 1 and 0 < w <= 1 - x + 1e-6 and 0 < h <= 1 - y + 1e-6
        if not ok:
            raise ValidationError("bad_boxes", f"Box of {key} must be [x, y, width, height] in fractions 0..1 inside the picture, or null.")
    return data
