Initial commit: MTG card scanner backend

FastAPI service that identifies Magic: The Gathering cards from photos
using Tesseract OCR and the Scryfall API.

## Architecture

POST /scan         — accepts an image, returns card name, set, prices,
                     and Scryfall image URL
POST /debug/scan   — returns the preprocessed image Tesseract receives,
                     with X-Sharpness-Score and X-Sharpness-Threshold
                     headers for tuning

Stack: Python 3.13, FastAPI, Tesseract (pytesseract), OpenCV, Pillow,
Scryfall fuzzy-name API, pytest.

## OCR Pipeline (utils/ocr_utils.py)

1. Sharpness gate — Laplacian variance on the raw crop; rejects images
   below SHARPNESS_THRESHOLD (100.0) before any preprocessing.

2. Name region crop — two zones tried in order:
     modern frame (post-2003): 5–15% height, 5–65% width
     old frame   (pre-2003):   2–8%  height, 5–65% width
   Right edge stops at 65% to exclude mana cost symbols.
   Images shorter than 150 px are treated as pre-cropped snippets
   and passed through as-is.

3. Preprocessing — RGBA→RGB → grayscale → upscale to 600 px height
   (Lanczos) → invert if predominantly dark → CLAHE (clipLimit 2.0,
   8×8 tile) → unsharp mask. No Otsu threshold (destroys blurry input).

4. OCR with confidence filtering — image_to_data (PSM 6, OEM 3); words
   below MIN_WORD_CONFIDENCE (60) are dropped before line selection.

5. Line selection — each surviving line is scored as alpha²/length,
   which rewards lines that are both long and purely alphabetic.
   "Incubation Druid" (14.1) reliably beats frame noise like "a rT a" (4.7).

## Scryfall integration (utils/scryfall_api.py)

- Fuzzy name endpoint with a custom User-Agent header (required by
  Scryfall; generic python-requests UA is rejected with HTTP 400).
- In-memory cache with 1-hour TTL to avoid redundant API calls.
- Fallback strategy: on 404, retries with progressively shorter
  word-prefix substrings (minimum 2 words) before giving up.

## Reliability

- Async-safe: Tesseract and Scryfall calls run in a thread pool via
  run_in_executor so the event loop is never blocked.
- File size capped at 10 MB; invalid image files return 400.
- Structured event log (scanner.log) for QUALITY, OCR_RESULT,
  SCRYFALL_FAIL, CROP_FALLBACK, and ERROR events.

## Tests (test_scanner.py — 12 passing)

- clean_ocr_text: 5 pure unit tests (line selection, symbol stripping,
  empty/garbage input, tie-breaking by length)
- Sharpness gate: 4 image tests (sharp full card, two sharp snippets,
  super-blurry below threshold)
- OCR pipeline: 3 end-to-end image tests (Incubation Druid, Mockingbird,
  Xyris, the Writhing Storm)
