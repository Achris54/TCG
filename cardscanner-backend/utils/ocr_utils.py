# ------------------
# Utility/Helper Functions
# ------------------

import cv2
import numpy as np
from PIL import Image
import pytesseract
from pytesseract import Output
import re

# Laplacian variance below this is considered too blurry for reliable OCR.
# Tune this value based on logged sharpness scores from real images.
SHARPNESS_THRESHOLD = 100.0


# ---------------------------
# 1️⃣ Image Quality Assessment
# ---------------------------

def assess_sharpness(image) -> float:
    """
    Returns a sharpness score using Laplacian variance.
    Measures edge energy in the image — blurry images have very low scores.
    Typical ranges: <50 = very blurry, 50-200 = degraded, >200 = usable, >500 = sharp.
    Applied to the cropped region BEFORE preprocessing so upscaling doesn't inflate the score.
    """
    gray = np.array(image.convert('L'))
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


# ---------------------------
# 2️⃣ Image Preprocessing
# ---------------------------

def preprocess_image(image):
    """
    Prepares image for OCR: handles RGBA, converts to grayscale, upscales if needed.
    Skips external binarization — Tesseract's LSTM engine handles that better internally.
    Returns a PIL Image (not numpy array).
    """
    # Drop alpha channel if present so cvtColor gets exactly 3 channels
    if image.mode == 'RGBA':
        image = image.convert('RGB')

    # Convert PIL → NumPy for OpenCV
    image_np = np.array(image)
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)

    # Upscale if too small — more pixels give Tesseract more to work with
    h, w = gray.shape
    if h < 600:
        scale = 600 / h
        gray = cv2.resize(gray, (int(w * scale), 600), interpolation=cv2.INTER_LANCZOS4)

    # Tesseract expects dark text on light background.
    # If the image is predominantly dark, invert it.
    if gray.mean() < 127:
        gray = cv2.bitwise_not(gray)

    # CLAHE — normalizes local contrast so faint or unevenly-lit text becomes more distinct.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # Unsharp mask — sharpens clean text and recovers some edge detail on blurry images.
    blur = cv2.GaussianBlur(gray, (0, 0), 3)
    gray = cv2.addWeighted(gray, 1.5, blur, -0.5, 0)

    return Image.fromarray(gray)


# ---------------------------
# 3️⃣ Name Region Cropping
# ---------------------------

# Ordered list of name bar zones to attempt, most likely first.
# Tuples are (top%, bottom%, left%, right%) as fractions of image dimensions.
# Right stops at 65% to exclude mana cost icons on all frame types.
CROP_ZONES = [
    (0.05, 0.15, 0.05, 0.65),  # Modern frame (post-2003 card frame update)
    (0.02, 0.08, 0.05, 0.65),  # Old frame (pre-2003): name sits higher up
]


def get_name_crops(image):
    """
    Returns an ordered list of name region crops to attempt OCR on.
    For small snippets (already isolated to the name bar), returns the image as-is.
    For full card images, returns one crop per zone in CROP_ZONES.
    The caller should try each in order and stop at the first non-empty result.
    """
    width, height = image.size

    # Small snippet — already isolated to the name region
    if height < 150:
        return [image]

    return [
        image.crop((
            int(width * left),
            int(height * top),
            int(width * right),
            int(height * bottom),
        ))
        for top, bottom, left, right in CROP_ZONES
    ]


# Words with Tesseract confidence below this are dropped before line selection.
# Raise to be stricter (fewer false positives), lower to be more permissive.
MIN_WORD_CONFIDENCE = 60


# ---------------------------
# 4️⃣ OCR Extraction
# ---------------------------
def extract_text_with_confidence(image, config: str) -> str:
    """
    Runs Tesseract and returns only words it's confident about (>= MIN_WORD_CONFIDENCE).
    Uses image_to_data instead of image_to_string so we get per-word confidence scores.
    Low-confidence words (frame noise, garbled characters) are discarded before
    the text reaches clean_ocr_text, giving the line-scorer cleaner input to work with.
    Returns newline-separated lines of high-confidence words.
    """
    data = pytesseract.image_to_data(image, config=config, output_type=Output.DICT)

    lines = {}
    for i in range(len(data['conf'])):
        conf = int(data['conf'][i])
        if conf < MIN_WORD_CONFIDENCE:  # also drops -1 (non-word rows)
            continue
        word = data['text'][i].strip()
        if not word:
            continue
        line_key = (data['block_num'][i], data['par_num'][i], data['line_num'][i])
        lines.setdefault(line_key, []).append(word)

    if not lines:
        return ""

    return "\n".join(" ".join(words) for words in lines.values())


# ---------------------------
# 5️⃣ OCR Cleaning / Filtering
# ---------------------------
def clean_ocr_text(text: str) -> str:
    """
    Cleans OCR output and returns the single best line.
    PSM 6 often returns multiple lines including frame noise — we score each line
    by its alpha character density and return the winner.
    'Incubation Druid' (0.93) beats 'a rT a' (0.67) or 'a os' (0.75).
    """
    if not text:
        return ""

    best_line = ""
    best_score = -1.0

    for line in text.splitlines():
        # Strip garbage characters from this line
        line = re.sub(r"^[^A-Za-z]+", "", line)
        line = re.sub(r"[^A-Za-z]+$", "", line)
        line = re.sub(r"[^A-Za-z0-9,\'\- ]", "", line)
        line = " ".join(line.split())

        if not line:
            continue

        # Score = alpha² / len — rewards lines that are both long and pure.
        # "Incubation Druid" (225/16=14.1) beats "noise" (25/5=5.0) and "a" (1/1=1.0).
        alpha = sum(c.isalpha() for c in line)
        score = (alpha * alpha) / len(line)

        if score > best_score or (score == best_score and len(line) > len(best_line)):
            best_score = score
            best_line = line

    return best_line
