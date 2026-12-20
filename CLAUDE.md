# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Product

`entro` is a **Windows desktop app**. The user picks sales-sheet image(s) and types a date; the app extracts every customer record into JSON, then writes an Excel workbook from that JSON:

- workbook filename = the date the user entered
- column headers = the JSON record keys
- one row per JSON record

Everything in `src/` is a piece of that pipeline at a different stage of completeness. Python 3.12, no tests, not currently a git repository.

The whole flow is wired: `src/main.py` (GUI) → `src/service.py` (OCR) → `src/excel.py` (workbook). The GUI calls those functions **in-process on a worker thread** — no local server, no port, so the PyInstaller build is a single `.exe` that works offline. `src/api.py` exposes the same extractor over HTTP for testing it without the GUI; it is not on the app's path.

| Piece | File |
| --- | --- |
| GUI: date, image picker, progress, results | `src/main.py` |
| Images → JSON (OCR + rule engine) | `src/service.py` |
| JSON → Excel named by date | `src/excel.py` |
| HTTP wrapper (testing only) | `src/api.py` |
| Gemini Vision prototype (standalone) | `src/trash.py` |

`src/trash.py` is a separate experiment on an incompatible JSON shape (`{"YYYY-MM-DD": [records]}`) with its own Excel writer. Changes to the product path do not apply to it.

## Commands

All commands assume the venv is active (`source .venv/bin/activate`) and are run **from the project root** — `src/api.py` uses the absolute import `from src.service import ...`, so running from inside `src/` breaks it.

```bash
pip install -r requirements.txt

# The app
python src/main.py          # or: python -m src.main

# Sheets -> JSON (-> Excel). One date, any number of images.
python src/service.py sheet1.jpg sheet2.jpg 20-12-2026 --warnings --excel output
python src/service.py sheet.jpg 20-12-2026 --customers "Forline,ASIF" -v --debug-dir out/

# API
uvicorn src.api:app --reload
curl -F "images=@sheet1.jpg" -F "images=@sheet2.jpg" -F "date=20-12-2026" \
     http://localhost:8000/extract

# Gemini prototype (interactive prompts; single image; YYYY-MM-DD)
python src/trash.py
```

## Prerequisites not installed by pip

- **Tesseract binary** — `pytesseract` shells out to it and it is *not* on PATH in this environment. `brew install tesseract` for local work. It is a separate install on Windows too, and `pytesseract.pytesseract.tesseract_cmd` must point at the `.exe`; this is a packaging decision for the PyInstaller build, since the engine cannot be bundled by pip.
- **`GEMINI_API_KEY` in a `.env`** — `src/trash.py` raises at *import* time if it is missing, so even importing that module fails without it. `.env.*` is gitignored. The Gemini path also needs network access at runtime, which the OCR path does not.

## Architecture

### `src/service.py` — the OCR pipeline

Three numbered stages, mirrored by the section banners in the file:

1. **OpenCV preprocessing** — `preprocess()` chains `load_image` → `resize_for_ocr` (targets ~2400px long side, the size where handwriting OCRs best) → `detect_document` (finds the paper as a low-saturation bright quad and perspective-corrects; silently returns the input unchanged when no convincing quad is found) → denoise → adaptive threshold → `estimate_skew`/`rotate`. Then `detect_ruled_lines` + `erase_lines` wipe hand-drawn grid lines so they aren't OCR'd as characters.
2. **Tesseract** — `ocr_words` collects words with confidence and bounding boxes (`--oem 1 --psm 6`). Numeric cells are re-read by `ocr_region_vote`, which renders several variants of the crop with a digit whitelist and medoid-votes the result.
3. **Rule engine** — records are found by *position*, not by grid lines: `group_by_record` splits on "Customer" anchors (`is_customer_anchor`), `split_rows` groups words into rows by vertical overlap, and `parse_record` maps each row's label to a canonical field.

Field mapping is driven by three module-level tables near the top of the file. Change these, not the parsing code, to support a new sheet layout — and note that `RECORD_TEMPLATE`'s key order is what becomes the Excel column order:

- `FIELD_ALIASES` — canonical output field → labels people actually write. Matching is fuzzy via `difflib` (`match_field`, min score 0.6), which is why "jlern" resolves to `item`.
- `RECORD_TEMPLATE` / `BOOLEAN_FIELDS` / `PRESENCE_FLAG_FIELDS` — output shape and defaults. A field in `PRESENCE_FLAG_FIELDS` (currently `rr`) is `True` merely because the label was written, with no value.
- `DIGIT_FIXES` — OCR confusion repairs (`O`→`0`, `S`→`5`…) applied only inside numeric cleaners, never to names.

**Losing a record is the failure mode to watch.** A record exists only if its "Customer" label is recognised, so `is_customer_anchor` is deliberately looser than a normal field match: it scores against `CUSTOMER_ANCHOR_ALIASES` only (not the generic `name`/`party` aliases) at `CUSTOMER_ANCHOR_MIN_SCORE = 0.5`, and requires customer to beat every other field *strictly* — values like "Fabe" (False) and "dome" (done) tie with `name` at 0.5 and would otherwise anchor a phantom record mid-sheet.

When a label is mangled past even that, `split_merged_records` is the backstop. The missed record's rows get handed to the record above, and `parse_record` fills each field once and then stops — so those rows are silently dropped and the record disappears. Since labels are written in a fixed order, a field appearing twice in one group means a new record started: split there, carrying back the preceding *unrecognised* rows, which are the new record's customer and item lines. Note the item label (`jlern`, `thm`, `hem`) routinely fails to match and reaches `item` through the positional fallback, which is why the carry-back walks back over **all** consecutive unmatched rows rather than one.

A consequence worth knowing: when an anchor is lost, the recovered record is emitted inside the group it was absorbed into, so sheet order can shift (left-top, left-bottom, right-top rather than reading order).

Booleans come from `parse_bool` (fuzzy, so "Tme"/"Fabe" still resolve) or from `detect_checkbox`, which measures ink density in the row to read a tick-box. `snap_to_known` pulls OCR'd names onto a caller-supplied `known_customers` master list — the GUI should feed the customer master list through here, since it is the main defence against a misread name creating a bogus row.

`include_warnings=True` adds a list of low-confidence/missing fields, each tagged with the record index and customer name. This exists to drive a confirmation step in the UI: show the user the specific cells to double-check before the Excel is written. Records where `customer_name`, `item` and `price` are all empty are dropped silently.

#### Multi-sheet aggregation

`create_json_from_images(images, date, ...)` is the entry point the app uses; `create_json_from_image` (singular) stays as the per-sheet worker. Records are concatenated in the order the images are given, so one date always produces one JSON and one workbook.

Two deliberate choices, both because this is a sales record and silent loss is the worst outcome:

- **A failed sheet does not abort the batch** and does not vanish — it lands in `result["errors"]` as `{"source", "error"}`. Any caller must show that list; otherwise a day's takings disappear with a successful-looking workbook.
- **Duplicate records are flagged, never dropped.** Two images of the same sheet and a genuine repeat order look identical, so `create_json_from_images` adds a warning naming the earlier row and keeps both.

Per-sheet warning indices are rebased onto the combined record list and tagged with a `source` sheet name. `labels=` supplies those names for raw upload bytes, which carry no filename.

### `src/excel.py` — the workbook

`generate_excel_from_json(data, out_dir)` consumes the pipeline shape directly and writes `<out_dir>/<date_value>.xlsx`. Columns come from `RECORD_TEMPLATE`'s key order via `COLUMNS`, so adding a field in `service.py` is enough to make it appear — nothing here needs changing. Formatting: frozen header, auto-filter, column widths fitted to content and capped at 50.

Refusing to write is intentional in two cases: a JSON without `date_value`/`date` keys (catches the `trash.py` shape being passed in by mistake), and zero records — a workbook named after the date but empty reads as "no sales that day".

When warnings are present it adds a **"Check these"** sheet — row number as it appears in the Customers sheet, source image, customer, and the issue — so the user can verify the uncertain cells against the paper. Pass `warnings_sheet=False` to suppress it.

### `src/trash.py` — Gemini prototype

Self-contained second path: `gemini-2.5-flash` vision prompt → JSON → `output/<date>.xlsx`, single image, interactive prompts. It duplicates the field list (`EXPECTED_FIELDS`), boolean coercion, and Excel writing rather than importing them, and uses the incompatible JSON shape described above. Treat it as an experiment kept for comparison, not part of the product path.

### `src/main.py` — the app

customtkinter window: date (defaults to today), multi-select image picker with a removable list, optional customer master list, output folder, then Generate.

Three things that constrain any change here:

- **The OCR runs on a worker thread.** A 2400px page through Tesseract takes seconds and would freeze the window. `run_extraction` is the thread body and *never touches a widget* — it posts `("status"|"done"|"failed", payload)` to a `queue.Queue`, which `_drain` pumps on the Tk thread via `after()`. Tk is not thread-safe; keep new work on that side of the queue.
- **Skipped sheets are surfaced loudly.** `data["errors"]` becomes a listed warning in the log *and* a warning dialog, because the failure mode that matters is a successful-looking workbook that is quietly missing a day's sheet.
- **`configure_tesseract()` runs at startup** and disables the Generate button with an actionable message if the engine is missing, rather than letting the error surface from inside OCR. It checks `TESSERACT_CMD`, `PATH`, then the standard Windows and Homebrew install locations.

`app_dir()` resolves the default output folder next to the `.exe` when frozen, and to the project root otherwise. A `sys.path` bootstrap near the imports lets the file run both as `python src/main.py` and as `python -m src.main`. `pyinstaller` is in the requirements for producing the Windows `.exe`.
