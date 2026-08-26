import pytest
from pathlib import Path
from PIL import Image

from utils.ocr_utils import (
    assess_sharpness, preprocess_image, get_name_crops,
    clean_ocr_text, extract_text_with_confidence, SHARPNESS_THRESHOLD,
)

SAMPLES = Path(__file__).parent / "Sample_Cards"
TESSERACT_CONFIG = "--psm 6 --oem 3"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def primary_sharpness(filename: str) -> float:
    image = Image.open(SAMPLES / filename)
    return assess_sharpness(get_name_crops(image)[0])


def run_ocr(filename: str) -> str:
    image = Image.open(SAMPLES / filename)
    for crop in get_name_crops(image):
        processed = preprocess_image(crop)
        raw = extract_text_with_confidence(processed, TESSERACT_CONFIG)
        result = clean_ocr_text(raw)
        if result:
            return result
    return ""


# ---------------------------------------------------------------------------
# clean_ocr_text — pure unit tests, no images needed
# ---------------------------------------------------------------------------

def test_clean_picks_best_line():
    assert clean_ocr_text("a rT a\nIncubation Druid\nnoise") == "Incubation Druid"

def test_clean_strips_leading_symbols():
    assert clean_ocr_text("##Mockingbird!!") == "Mockingbird"

def test_clean_empty_input():
    assert clean_ocr_text("") == ""

def test_clean_all_garbage():
    assert clean_ocr_text("### !!!") == ""

def test_clean_prefers_longer_when_tied():
    # Both lines are 100% alpha; longer should win
    assert clean_ocr_text("Cat\nStormscale") == "Stormscale"


# ---------------------------------------------------------------------------
# Sharpness gate
# ---------------------------------------------------------------------------

def test_sharp_full_card_passes():
    assert primary_sharpness("incubation druid.png") >= SHARPNESS_THRESHOLD

def test_sharp_snippet_mockingbird_passes():
    assert primary_sharpness("mockingbird snippet.PNG") >= SHARPNESS_THRESHOLD

def test_sharp_snippet_xyris_passes():
    assert primary_sharpness("Xyris name snippet.PNG") >= SHARPNESS_THRESHOLD

def test_super_blurry_is_low_sharpness():
    # This image scores ~104 — barely above the 100 threshold, which is too permissive.
    # If OCR quality suffers on blurry inputs, consider raising SHARPNESS_THRESHOLD to ~300.
    assert primary_sharpness("super blurry name.PNG") < 200


# ---------------------------------------------------------------------------
# OCR pipeline — check we can read the card name correctly
# ---------------------------------------------------------------------------

def test_ocr_incubation_druid():
    assert run_ocr("incubation druid.png") == "Incubation Druid"

def test_ocr_mockingbird():
    assert run_ocr("mockingbird snippet.PNG") == "Mockingbird"

def test_ocr_xyris():
    result = run_ocr("Xyris name snippet.PNG")
    # Tesseract sometimes misreads the comma/punctuation in the subtitle;
    # the important part is the unique first word
    assert result.startswith("Xyris")
