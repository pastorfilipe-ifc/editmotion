"""Smoke tests that need no video, model or network."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from common import DEFAULTS, contrast, merge, norm  # noqa: E402


def test_norm_strips_accents_and_case():
    assert norm("Graça") == "graca"


def test_contrast_white_on_black_is_high():
    assert contrast("#FFFFFF", "#000000") > 15


def test_merge_keeps_defaults():
    style = merge(DEFAULTS, {"caption": {"words_per_page": 2}})
    assert style["caption"]["words_per_page"] == 2
    assert style["caption"]["size_pct"] == DEFAULTS["caption"]["size_pct"]


def test_example_words_are_ordered():
    data = json.loads((ROOT / "examples" / "words.example.json").read_text())
    starts = [w["start"] for w in data["words"]]
    assert starts == sorted(starts)
    assert all(w["end"] > w["start"] for w in data["words"])


def test_styles_are_valid_json():
    for path in (ROOT / "styles").glob("*.json"):
        json.loads(path.read_text())
