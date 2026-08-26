# main.py
from utils.logging_utils import log_event
from utils.scryfall_api import search_card_with_fallback
from utils.ocr_utils import (
    preprocess_image, get_name_crops, clean_ocr_text,
    extract_text_with_confidence, assess_sharpness, SHARPNESS_THRESHOLD)
import asyncio
import functools
import io

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import Response
from PIL import Image, UnidentifiedImageError
import pytesseract

# uniform text block — more robust than psm 7 on blurry/imperfect images
TESSERACT_CONFIG = "--psm 6 --oem 3"

# Import helper modules

app = FastAPI()

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


@app.get("/")
def root():
    return {"message": "Card Scanner Backend (Scryfall + OCR) is running"}


@app.post("/debug/scan")
async def debug_scan(file: UploadFile = File(...)):
    """Returns the preprocessed image so you can see exactly what Tesseract receives."""
    contents = await file.read()

    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413, detail="File too large. Maximum size is 10MB.")

    try:
        image = Image.open(io.BytesIO(contents))
    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400, detail="Invalid or unreadable image file.")

    # Debug always shows the primary (modern frame) crop zone
    primary_crop = get_name_crops(image)[0]
    sharpness = assess_sharpness(primary_crop)
    processed = preprocess_image(primary_crop)

    buf = io.BytesIO()
    processed.save(buf, format="PNG")
    buf.seek(0)
    return Response(
        content=buf.read(),
        media_type="image/png",
        headers={"X-Sharpness-Score": f"{sharpness:.1f}", "X-Sharpness-Threshold": f"{SHARPNESS_THRESHOLD}"}
    )


@app.post("/scan")
async def scan_card(file: UploadFile = File(...)):
    contents = await file.read()

    # Guard: file size
    if len(contents) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413, detail="File too large. Maximum size is 10MB.")

    # Guard: valid image
    try:
        image = Image.open(io.BytesIO(contents))
    except UnidentifiedImageError:
        raise HTTPException(
            status_code=400, detail="Invalid or unreadable image file.")

    try:
        # 1️⃣ Get candidate crop zones; sharpness check on the primary zone
        crops = get_name_crops(image)
        sharpness = assess_sharpness(crops[0])
        log_event("QUALITY", f"Sharpness score: {sharpness:.1f} (threshold: {SHARPNESS_THRESHOLD})")

        if sharpness < SHARPNESS_THRESHOLD:
            raise HTTPException(
                status_code=422,
                detail=f"Image is too blurry to read reliably (sharpness: {sharpness:.0f}). Please provide a clearer photo."
            )

        # 2️⃣ OCR — try each crop zone in order, stop at first readable result
        loop = asyncio.get_event_loop()
        raw_text = ""
        cleaned_text = ""
        for zone_index, cropped in enumerate(crops):
            processed = preprocess_image(cropped)
            raw_text = await loop.run_in_executor(
                None, functools.partial(
                    extract_text_with_confidence, processed, TESSERACT_CONFIG)
            )
            cleaned_text = clean_ocr_text(raw_text)
            if cleaned_text:
                if zone_index > 0:
                    log_event("CROP_FALLBACK", f"Succeeded on crop zone {zone_index} (old frame)")
                break

        # 3️⃣ Log and validate
        log_event("OCR_RESULT", f"Raw: {raw_text} | Cleaned: {cleaned_text}")

        if not cleaned_text:
            raise HTTPException(
                status_code=422, detail="Could not extract readable text from image.")

        # 4️⃣ Search card — with fallback to shorter substrings if full text fails
        result, matched_query = await loop.run_in_executor(
            None, search_card_with_fallback, cleaned_text)
        if "error" in result:
            log_event("SCRYFALL_FAIL", f"No match for '{cleaned_text}' (all fallbacks exhausted)")
            raise HTTPException(status_code=404, detail=result["error"])
        if matched_query != cleaned_text:
            log_event("SCRYFALL_FALLBACK", f"Matched on '{matched_query}' (original: '{cleaned_text}'")

        # 5️⃣ Return structured response
        return {
            "raw_ocr": raw_text,
            "cleaned_ocr": cleaned_text,
            "card_name": result.get("name"),
            "set_name": result.get("set_name"),
            "prices": result.get("prices"),
            "image_url": result.get("image_uris", {}).get("normal")
        }

    except HTTPException:
        raise
    except pytesseract.TesseractNotFoundError:
        log_event("ERROR", "Tesseract is not installed or not found in PATH")
        raise HTTPException(
            status_code=500, detail="OCR engine unavailable. Tesseract is not installed.")
    except Exception as e:
        log_event("ERROR", f"Unexpected error during scan: {e}")
        raise HTTPException(
            status_code=500, detail="An unexpected error occurred during card scanning.")

# cd into the directory and then run venv\scripts\activate before the uvicorn main:app --reload to launch.
