"""
Minimal upload endpoint for sales_sheet_ocr.

    pip install fastapi uvicorn python-multipart
    uvicorn src.api:app --reload          # run from the project root

    curl -F "images=@sheet1.jpg" -F "images=@sheet2.jpg" \
         -F "date=20-12-2026" http://localhost:8000/extract
"""
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from src.service import create_json_from_images


app = FastAPI(title="Sales sheet OCR")

MAX_BYTES = 15 * 1024 * 1024
ALLOWED = {"image/jpeg", "image/png", "image/webp"}


@app.post("/extract")
async def extract(images: list[UploadFile] = File(..., description="one or more sheets for the same date"),
                  date: str = Form(..., description="DD-MM-YYYY"),
                  customers: Optional[str] = Form(None,
                      description="comma-separated known customer names"),
                  warnings: bool = Form(True)):
    payloads, labels = [], []
    for image in images:
        if image.content_type not in ALLOWED:
            raise HTTPException(415, f"{image.filename}: upload a JPEG, PNG or WEBP image.")
        data = await image.read()
        if len(data) > MAX_BYTES:
            raise HTTPException(413, f"{image.filename}: larger than 15 MB.")
        payloads.append(data)
        labels.append(image.filename or f"image {len(labels) + 1}")

    known = [c.strip() for c in customers.split(",") if c.strip()] if customers else None
    try:
        # OCR is CPU-bound: keep it off the event loop
        return await run_in_threadpool(create_json_from_images, payloads, date,
                                       known_customers=known,
                                       include_warnings=warnings,
                                       labels=labels)
    except ValueError as e:
        raise HTTPException(422, str(e))
