"""
sales_sheet_ocr.py
==================

Turn a photo of a hand-written / printed sales sheet into structured JSON.

Pipeline
--------
1. OpenCV image processing
     - detect document boundary (paper vs. background) + perspective-correct
     - grayscale, denoise, flatten lighting
     - adaptive thresholding
     - deskew (projection-profile search)
     - detect hand-drawn grid lines and erase them before OCR
2. Tesseract OCR
     - words + confidences + positions for the page (image_to_data)
     - numeric values re-read with a digit whitelist under several
       renderings, then majority (medoid) voted
3. Rule engine
     - records found by "Customer" anchors and word positions (works for
       any grid layout, even when the separator lines are incomplete)
     - fuzzy, order-aware label matching ("jlern" -> item, "pure" -> price)
     - OCR character repair (O->0, l->1, S->5 ...), quantity 8x4 -> 8*4
     - booleans (True / Tme / Fabe), presence flags (RR), tick-boxes
     - optional customer master list to snap names ("ASIE" -> "ASIF")
     - warnings for low-confidence / suspicious values

Usage
-----
    from sales_sheet_ocr import create_json_from_image
    data = create_json_from_image("sheet.jpg", "20-12-2026",
                                  known_customers=["Forline", "ASIF", "Firo"],
                                  include_warnings=True)

    # CLI
    python sales_sheet_ocr.py sheet.jpg 20-12-2026 \
        --customers "Forline,ASIF,Firo" --warnings [--debug-dir out/]

Requirements
------------
    pip install opencv-python-headless pytesseract numpy
    apt install tesseract-ocr          # or brew install tesseract
"""

from __future__ import annotations

import argparse
import difflib
import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Iterable, Optional, Union

import cv2
import numpy as np
import pytesseract

log = logging.getLogger(__name__)

ImageInput = Union[str, os.PathLike, bytes, bytearray, np.ndarray]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

# Canonical output field -> the labels people actually write on the sheet.
FIELD_ALIASES: dict[str, list[str]] = {
    "customer_name": ["customer", "customer name", "cust", "name", "party"],
    "item": ["item", "item no", "item code", "code"],
    "quantity": ["value", "qty", "quantity", "size"],
    "price": ["price", "amount", "rate", "total"],
    "type_of_payment": ["top", "type of payment", "payment", "pay"],
    "rr": ["rr"],
    "GST": ["gst"],
    "complaint": ["complaint", "complain"],
}

# Output order / defaults for a record.
RECORD_TEMPLATE: dict[str, Any] = {
    "customer_name": "",
    "item": "",
    "quantity": "",
    "price": "",
    "type_of_payment": False,
    "rr": False,
    "GST": False,
    "complaint": False,
}

BOOLEAN_FIELDS = {"type_of_payment", "rr", "GST", "complaint"}

# Fields whose mere presence (label written, no value) means True.
PRESENCE_FLAG_FIELDS = {"rr"}

TRUE_WORDS = ["true", "yes", "y", "t", "1", "ok", "done", "paid", "✓", "✔"]
FALSE_WORDS = ["false", "no", "n", "f", "0", "x", "nil", "unpaid", "✗", "✘"]

# OCR confusions to repair in numeric fields.
DIGIT_FIXES = str.maketrans({
    "O": "0", "o": "0", "Q": "0", "D": "0", "U": "0",
    "l": "1", "I": "1", "i": "1", "|": "1", "!": "1", "]": "1", "[": "1",
    "Z": "2", "z": "2",
    "S": "5", "s": "5", "$": "5",
    "G": "6", "b": "6",
    "Y": "4", "y": "4", "A": "4", "h": "4",
    "T": "7",
    "B": "8",
    "g": "9", "q": "9",
})

KEY_VALUE_SEPARATORS = r"[:=;~\-–—>]+"

TESSERACT_CONFIG = "--oem 1 --psm 6"

# Reading a record hinges on spotting its "Customer" label, so it is matched
# on its own terms: only the unambiguous aliases (not the generic "name" /
# "party" from FIELD_ALIASES) and a lower bar than a normal field match.
# Handwriting read as "Cuidoms" scores 0.55. See is_customer_anchor.
CUSTOMER_ANCHOR_ALIASES = ["customer", "customer name", "cust"]
CUSTOMER_ANCHOR_MIN_SCORE = 0.5



# --------------------------------------------------------------------------- #
# Data classes
# --------------------------------------------------------------------------- #

@dataclass
class Word:
    """One OCR'd word with its position on the processed page."""
    text: str
    conf: float
    x: int
    y: int
    w: int
    h: int

    @property
    def right(self) -> int:
        return self.x + self.w

    @property
    def cy(self) -> float:
        return self.y + self.h / 2


# --------------------------------------------------------------------------- #
# 1. OpenCV – image processing
# --------------------------------------------------------------------------- #

def load_image(image: ImageInput) -> np.ndarray:
    """Load an image from a path, raw bytes (e.g. an upload) or ndarray."""
    if isinstance(image, np.ndarray):
        img = image
    elif isinstance(image, (bytes, bytearray)):
        img = cv2.imdecode(np.frombuffer(image, np.uint8), cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(os.fspath(image), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode the uploaded image.")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def resize_for_ocr(img: np.ndarray, target_long_side: int = 2400) -> np.ndarray:
    """Phone photos of handwriting OCR best with ~30-40 px tall characters."""
    h, w = img.shape[:2]
    scale = target_long_side / max(h, w)
    if abs(scale - 1) < 0.05:
        return img
    interp = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=interp)


def _order_corners(pts: np.ndarray) -> np.ndarray:
    pts = pts.reshape(4, 2).astype(np.float32)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()],
                     pts[s.argmax()], pts[d.argmax()]], dtype=np.float32)


def _is_reasonable_quad(quad: np.ndarray, tol_deg: float = 25) -> bool:
    """Reject warped junk: every corner angle must be within 90 +- tol."""
    p = _order_corners(quad)
    for i in range(4):
        a, b, c = p[i - 1], p[i], p[(i + 1) % 4]
        v1, v2 = a - b, c - b
        cos = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)
        if abs(np.degrees(np.arccos(np.clip(cos, -1, 1))) - 90) > tol_deg:
            return False
    return True


def detect_document(img: np.ndarray) -> np.ndarray:
    """Find the paper sheet and warp it to a flat, top-down view.

    Looks for the paper as a low-saturation bright region (works on
    coloured / patterned backgrounds), then as a plain bright region.
    Returns the input unchanged if no convincing quadrilateral is found.
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    candidates = []
    # (a) white paper = low saturation + bright; robust on coloured /
    #     patterned backgrounds (tablecloth, desk, bedsheet)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    s_ch, v_ch = hsv[..., 1], cv2.GaussianBlur(hsv[..., 2], (7, 7), 0)
    v_thr, _ = cv2.threshold(v_ch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    paper = ((s_ch < 22) & (v_ch > min(v_thr, 85))).astype(np.uint8) * 255
    paper = cv2.morphologyEx(paper, cv2.MORPH_OPEN, np.ones((15, 15), np.uint8))
    paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    candidates.append(paper)
    # (b) plain brightness (paper on dark desk)
    _, bright = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    candidates.append(bright)

    for mask in candidates:
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:3]:
            area = cv2.contourArea(c)
            if area < 0.25 * h * w or area > 0.98 * h * w:
                continue
            hull = cv2.convexHull(c)
            approx = None
            for eps in (0.01, 0.02, 0.03, 0.05):
                a = cv2.approxPolyDP(hull, eps * cv2.arcLength(hull, True), True)
                if len(a) == 4:
                    approx = a
                    break
            if approx is None or not _is_reasonable_quad(approx):
                continue
            if area / max(cv2.contourArea(approx), 1) < 0.85:   # ragged blob
                continue
            src = _order_corners(approx)
            wa = np.linalg.norm(src[1] - src[0]); wb = np.linalg.norm(src[2] - src[3])
            ha = np.linalg.norm(src[3] - src[0]); hb = np.linalg.norm(src[2] - src[1])
            W, H = int(max(wa, wb)), int(max(ha, hb))
            dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
            M = cv2.getPerspectiveTransform(src, dst)
            log.debug("document boundary found (%.0f%% of image)", 100 * area / (h * w))
            return cv2.warpPerspective(img, M, (W, H), flags=cv2.INTER_CUBIC,
                                       borderMode=cv2.BORDER_REPLICATE)
    log.debug("no document boundary found; using full image")
    return img


def to_grayscale(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def remove_noise(gray: np.ndarray) -> np.ndarray:
    """Non-local-means denoise + flatten uneven lighting (shadows, glare)."""
    den = cv2.fastNlMeansDenoising(gray, None, h=10, templateWindowSize=7,
                                   searchWindowSize=21)
    bg = cv2.medianBlur(cv2.dilate(den, np.ones((7, 7), np.uint8)), 31)
    flat = cv2.divide(den, bg, scale=255)
    return cv2.normalize(flat, None, 0, 255, cv2.NORM_MINMAX)


def threshold(gray: np.ndarray) -> np.ndarray:
    """Binary image: ink = 0 (black), paper = 255 (white)."""
    return cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 41, 15)


def estimate_skew(binary: np.ndarray, max_angle: float = 10.0,
                  step: float = 0.25) -> float:
    """Skew angle (deg) by projection-profile search: the rotation at which
    horizontal ink rows (text lines, ruled lines) are sharpest wins.
    Robust to slanted handwriting, unlike Hough on character strokes."""
    inv = 255 - binary
    small = cv2.resize(inv, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    h, w = small.shape
    center = (w / 2, h / 2)

    def score(a: float) -> float:
        M = cv2.getRotationMatrix2D(center, a, 1.0)
        r = cv2.warpAffine(small, M, (w, h), flags=cv2.INTER_NEAREST)
        prof = r.sum(axis=1, dtype=np.float64)
        return float(np.sum(np.diff(prof) ** 2))

    coarse = np.arange(-max_angle, max_angle + 1e-6, 1.0)
    best = max(coarse, key=score)
    fine = np.arange(best - 1, best + 1 + 1e-6, step)
    return float(max(fine, key=score))


def rotate(img: np.ndarray, angle: float, border: int = 255) -> np.ndarray:
    if abs(angle) < 0.2:
        return img
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def preprocess(image: ImageInput) -> tuple[np.ndarray, np.ndarray]:
    """Full OpenCV stage. Returns (clean_gray, binary)."""
    img = resize_for_ocr(load_image(image))
    img = detect_document(img)
    gray = remove_noise(to_grayscale(img))
    binary = threshold(gray)
    angle = estimate_skew(binary)
    log.debug("deskew angle %.2f deg", angle)
    gray, binary = rotate(gray, angle), rotate(binary, angle)
    return gray, binary


# ---- grid / record segmentation ------------------------------------------ #

def detect_ruled_lines(binary: np.ndarray) -> np.ndarray:
    """Mask of the hand-drawn grid lines separating records.

    Hand-ruled lines are neither perfectly straight nor axis-aligned, so we
    combine (a) morphological opening for straight lines with (b) long
    probabilistic-Hough segments for slanted / wobbly ones. Lines are drawn
    thick to bridge small pen gaps.
    """
    inv = 255 - binary
    h, w = inv.shape
    short = min(h, w)
    mask = np.zeros_like(inv)

    # (a) straight horizontal / vertical strokes
    horiz = cv2.morphologyEx(inv, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (w // 6, 1)))
    vert = cv2.morphologyEx(inv, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (1, h // 8)))
    mask |= horiz | vert

    # (b) long slanted segments
    thin = cv2.ximgproc.thinning(inv) if hasattr(cv2, "ximgproc") else inv
    segs = cv2.HoughLinesP(thin, 1, np.pi / 360, threshold=int(short * 0.12),
                           minLineLength=int(short * 0.22), maxLineGap=int(short * 0.015))
    if segs is not None:
        for x1, y1, x2, y2 in np.asarray(segs).reshape(-1, 4):
            ang = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
            # keep near-horizontal or near-vertical (grid), drop diagonals
            if ang < 20 or ang > 160 or 70 < ang < 110:
                cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, 3)

    # cover the full pen width and small wobbles
    return cv2.dilate(mask, np.ones((7, 7), np.uint8))


def erase_lines(gray: np.ndarray, line_mask: np.ndarray) -> np.ndarray:
    """Paint grid lines white so Tesseract doesn't read them as '|' or '1'."""
    out = gray.copy()
    out[line_mask > 0] = 255
    return out


# --------------------------------------------------------------------------- #
# 2. Tesseract OCR
# --------------------------------------------------------------------------- #

def ocr_words(gray: np.ndarray, config: str = TESSERACT_CONFIG,
              min_conf: float = 0.0) -> list[Word]:
    """Words + confidence + bounding boxes for the whole page."""
    data = pytesseract.image_to_data(gray, config=config,
                                     output_type=pytesseract.Output.DICT)
    words = []
    for i, txt in enumerate(data["text"]):
        txt = txt.strip()
        conf = float(data["conf"][i])
        if not txt or conf < min_conf:
            continue
        words.append(Word(txt, conf, data["left"][i], data["top"][i],
                          data["width"][i], data["height"][i]))
    return words


def _crop_variants(crop: np.ndarray) -> Iterable[np.ndarray]:
    """A few renderings of the same crop; Tesseract errs differently on each."""
    bw = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    yield bw
    yield cv2.erode(bw, np.ones((2, 2), np.uint8))           # thicker strokes
    yield cv2.resize(bw, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)


def ocr_region_vote(gray: np.ndarray, boxes: list[tuple[int, int, int, int]],
                    whitelist: str, cleaner) -> tuple[str, float]:
    """Read a small value region several ways and majority-vote the result.

    Each box x {binarised, thickened, downscaled} x {psm 7, psm 8} is OCR'd
    with a restricted alphabet, cleaned, and counted. Returns
    (winner, agreement) where agreement is the winner's vote share (0-100).
    """
    H, W = gray.shape
    votes: dict[str, int] = {}
    total = 0
    for x, y, w, h in boxes:
        x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + w), min(H, y + h)
        if x1 - x0 < 5 or y1 - y0 < 5:
            continue
        for v in _crop_variants(gray[y0:y1, x0:x1]):
            v = cv2.copyMakeBorder(v, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=255)
            for psm in (7, 8):
                cfg = f"--oem 1 --psm {psm} -c tessedit_char_whitelist={whitelist}"
                txt = cleaner(pytesseract.image_to_string(v, config=cfg))
                total += 1
                if txt:
                    votes[txt] = votes.get(txt, 0) + 1
    if not votes:
        return "", 0.0
    # Medoid vote: the reading most similar to all readings, weighted by
    # their counts. Readings that dropped or doubled a digit ("54", "5540")
    # still lend most of their weight to the full value ("540"), so a
    # partial reading cannot simply out-vote it.
    def support(c: str) -> float:
        return sum(n * difflib.SequenceMatcher(None, c, r).ratio()
                   for r, n in votes.items())
    best = max(votes, key=lambda c: (support(c), votes[c], len(c)))
    return best, 100.0 * votes[best] / max(total, 1)


# --------------------------------------------------------------------------- #
# 3. Python rule engine
# --------------------------------------------------------------------------- #

def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()


def _similar(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio()


def match_field(label: str, min_score: float = 0.6) -> tuple[Optional[str], float]:
    """Fuzzy-map a written label ("Custom", "jlern", "pnice") to a field."""
    lab = _norm(label)
    if not lab:
        return None, 0.0
    best, best_score = None, 0.0
    for fld, aliases in FIELD_ALIASES.items():
        for alias in aliases:
            score = _similar(lab, alias)
            # very short labels (rr, gst, top) must be (nearly) exact
            if len(alias) <= 3 and score < 0.66:
                continue
            if score > best_score:
                best, best_score = fld, score
    return (best, best_score) if best_score >= min_score else (None, best_score)


def is_customer_anchor(word: Word) -> bool:
    """Is this word the "Customer" label that starts a record?

    Scored lower than a normal field match: losing an anchor loses a whole
    record (its rows are absorbed by the record above), so this errs towards
    accepting. The real guard is that "customer" must still beat every other
    field's aliases - "Complaint", "Value" and friends match their own labels
    far better, so they cannot be mistaken for an anchor at this threshold.
    """
    lab = _norm(word.text)
    if len(lab) < 4:
        return False
    score = max(_similar(lab, a) for a in CUSTOMER_ANCHOR_ALIASES)
    if score < CUSTOMER_ANCHOR_MIN_SCORE:
        return False
    # Must beat every other field strictly. The generic "name"/"party" aliases
    # are excluded above and the comparison is strict, because values such as
    # "Fabe" (False) and "dome" (done) tie with "name" at 0.5 and would
    # otherwise anchor a phantom record in the middle of a real one.
    other = max((_similar(lab, a)
                 for fld, aliases in FIELD_ALIASES.items()
                 if fld != "customer_name"
                 for a in aliases), default=0.0)
    return score > other


def is_separator(text: str) -> bool:
    """':' is often read as '.', '+', '»', '}', ';', '<', '*', '>' ..."""
    return bool(re.fullmatch(r"[\W_]+", text)) and not re.search(r"[✓✔✗✘]", text)


def strip_punct(text: str) -> str:
    return re.sub(r"^[^\w✓✔✗✘]+|[^\w✓✔✗✘]+$", "", text)


# ---- record grouping ------------------------------------------------------ #

def group_by_record(words: list[Word], page_w: int) -> list[list[Word]]:
    """Assign every word to a record, anchored on the 'Customer' labels.

    A word belongs to the anchor that is (1) not to its right and not below
    it, (2) in the right-most such column, and (3) the nearest one above.
    This handles any grid of records (1 x N, 2 x N, ...) without needing the
    hand-drawn separator lines to be complete.
    """
    anchors = [w for w in words if is_customer_anchor(w)]
    if not anchors:
        return [words] if words else []
    anchors.sort(key=lambda a: (a.y, a.x))
    x_tol = 0.06 * page_w
    groups: dict[int, list[Word]] = {id(a): [] for a in anchors}

    for wd in words:
        cands = [a for a in anchors
                 if a.x - x_tol <= wd.x + wd.w / 2 and a.y - a.h <= wd.cy]
        if not cands:
            continue                                  # header / background junk
        max_x = max(a.x for a in cands)
        same_col = [a for a in cands if a.x >= max_x - x_tol * 2]
        owner = max(same_col, key=lambda a: a.y)
        groups[id(owner)].append(wd)

    # reading order: top-to-bottom rows of anchors, left-to-right within a row
    med_h = float(np.median([a.h for a in anchors]))
    ordered: list[Word] = []
    rows: list[list[Word]] = []
    for a in anchors:
        if rows and abs(a.y - rows[-1][0].y) < 4 * med_h:
            rows[-1].append(a)
        else:
            rows.append([a])
    for r in rows:
        ordered.extend(sorted(r, key=lambda a: a.x))
    return [groups[id(a)] for a in ordered]


def split_merged_records(words: list[Word]) -> list[list[Word]]:
    """Split a group that actually holds more than one record.

    If a "Customer" label is mangled past recognition, that record has no
    anchor and :func:`group_by_record` hands its rows to the record above.
    ``parse_record`` fills each field once and stops, so the extra rows are
    dropped and the record vanishes from the output.

    The sheet's own structure gives it away: labels are written in a fixed
    order, so a field appearing twice means a new record started. Split there,
    and carry back the preceding unrecognised label row - that is the mangled
    customer line ("Cuidoms = Firo"), which ``parse_record`` then assigns to
    ``customer_name`` positionally.
    """
    rows = split_rows(words)
    if len(rows) < 2:
        return [words] if words else []

    chunks: list[list[list[Word]]] = [[]]
    seen: set[str] = set()
    for row in rows:
        fld, _value, _key = parse_row(row)
        if fld is not None and fld in seen:
            # Walk back over the rows whose labels were not recognised at all
            # ("Cuidoms = Firo", "jlern : 11" - item never matches, it relies
            # on parse_record's positional fallback). They are the start of
            # this new record, not the tail of the previous one.
            carry: list[list[Word]] = []
            while chunks[-1]:
                prev_fld, prev_value, _ = parse_row(chunks[-1][-1])
                if prev_fld is not None or not prev_value:
                    break
                carry.insert(0, chunks[-1].pop())
            chunks.append(carry)
            seen = set()
        if fld is not None:
            seen.add(fld)
        chunks[-1].append(row)

    return [[w for row in chunk for w in row] for chunk in chunks if chunk]


def split_rows(words: list[Word]) -> list[list[Word]]:
    """Cluster words into text rows by vertical centre."""
    if not words:
        return []
    med_h = float(np.median([w.h for w in words]))
    rows: list[list[Word]] = []
    for w in sorted(words, key=lambda w: w.cy):
        if rows and abs(w.cy - np.mean([r.cy for r in rows[-1]])) < 0.6 * med_h:
            rows[-1].append(w)
        else:
            rows.append([w])
    return [sorted(r, key=lambda w: w.x) for r in rows]


# ---- value cleaners --------------------------------------------------------- #

def parse_bool(value: str) -> Optional[bool]:
    """'True', 'Tme', 'brue', 'Fabe', 'yes', '✓' -> bool; None if unclear."""
    raw = value.strip()
    if not raw:
        return None
    if re.search(r"[✓✔]", raw):
        return True
    if re.search(r"[✗✘]", raw):
        return False
    v = _norm(raw).replace(" ", "")
    if not v:
        return None
    t = max(_similar(v, w) for w in TRUE_WORDS)
    f = max(_similar(v, w) for w in FALSE_WORDS)
    if max(t, f) >= 0.5 and t != f:
        return t > f
    # handwriting fallbacks: 'tru'/'rue'/'ue' endings vs 'als'/'lse'/'abe'
    if re.search(r"(ru|ue|me)$", v) or v[0] == "t":
        return True
    if re.search(r"(al|ls|se|be|bc|lc)", v) or v[0] == "f":
        return False
    return None


def clean_digits(value: str) -> str:
    """Repair OCR letters inside a numeric value and keep only digits."""
    return re.sub(r"[^0-9]", "", value.strip().translate(DIGIT_FIXES))


def clean_item(value: str) -> str:
    """Item codes keep leading zeros: 'O4O' -> '040'."""
    return clean_digits(value.replace(" ", ""))


def clean_quantity(value: str) -> str:
    """'8 x 4', '8X4', '8×4', '8*4' -> '8*4';  '4' -> '4'."""
    v = value.strip().replace(" ", "")
    parts = [clean_digits(p) for p in re.split(r"[xX×\*+]", v)]
    return "*".join(p for p in parts if p)


def clean_price(value: str) -> str:
    v = value.strip().replace(",", "").replace(" ", "")
    whole, dot, dec = v.partition(".")
    whole, dec = clean_digits(whole), clean_digits(dec)
    return f"{whole}.{dec}" if dot and dec else whole


def clean_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z .'&-]", "", value).strip(" .-'")
    return re.sub(r"\s+", " ", name)


# ---- checkbox --------------------------------------------------------------- #

def detect_checkbox(binary: np.ndarray, row_box: tuple[int, int, int, int]
                    ) -> Optional[bool]:
    """Find a small square on a text row; ticked/filled -> True, empty -> False.

    Used for boolean fields when no readable True/False word is present
    (e.g. printed forms with tick boxes).
    """
    x, y, w, h = row_box
    H, W = binary.shape
    roi = binary[max(0, y - h // 2): min(H, y + h + h // 2), max(0, x): W]
    if roi.size == 0:
        return None
    inv = 255 - roi
    cnts, _ = cv2.findContours(inv, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cnts:
        bx, by, bw, bh = cv2.boundingRect(c)
        if not (0.75 < bw / max(bh, 1) < 1.33 and 0.6 * h < bh < 2.5 * h):
            continue
        approx = cv2.approxPolyDP(c, 0.06 * cv2.arcLength(c, True), True)
        if len(approx) != 4:
            continue
        mx, my = bw // 5, bh // 5
        inner = inv[by + my: by + bh - my, bx + mx: bx + bw - mx]
        return bool(inner.size and (inner > 0).mean() > 0.12)
    return None


# ---- record parsing ------------------------------------------------------- #

@dataclass
class RecordParse:
    record: dict[str, Any]
    warnings: list[str]


NUMERIC_WHITELIST = {
    "item": "0123456789",
    "quantity": "0123456789xX",
    "price": "0123456789.",
}


def _drop_parenthetical(tokens: list[Word]) -> list[Word]:
    """'top (type of payment) : True' -> 'top : True'."""
    out, depth = [], 0
    for t in tokens:
        opens, closes = t.text.count("("), t.text.count(")")
        if depth == 0 and not opens:
            out.append(t)
        depth = max(0, depth + opens - closes)
    return out


def parse_row(row: list[Word]) -> tuple[Optional[str], list[Word], Word]:
    """-> (field, value_tokens, key_token)."""
    tokens = [t for t in _drop_parenthetical(row) if not is_separator(t.text)]
    if not tokens:
        return None, [], row[0]
    key_tok = tokens[0]
    fld, _ = match_field(strip_punct(key_tok.text))
    value = tokens[1:]
    # a colon misread as a lone glyph ("3", "1", "i") right after the key
    if fld in NUMERIC_WHITELIST and len(value) > 1 and len(strip_punct(value[0].text)) <= 1:
        value = value[1:]
    return fld, value, key_tok


def snap_to_known(name: str, known: Optional[list[str]], cutoff: float = 0.6
                  ) -> str:
    """'ASIE' -> 'ASIF' when a customer master list is supplied."""
    if not name or not known:
        return name
    lower = {k.lower(): k for k in known}
    hit = difflib.get_close_matches(name.lower(), list(lower), n=1, cutoff=cutoff)
    return lower[hit[0]] if hit else name


def parse_record(words: list[Word], gray: np.ndarray, binary: np.ndarray,
                 known_customers: Optional[list[str]] = None) -> RecordParse:
    """Rule engine: words of one record -> one JSON record."""
    rec = dict(RECORD_TEMPLATE)
    seen: set[str] = set()
    warnings: list[str] = []

    order = list(RECORD_TEMPLATE)
    pos = 0                                    # next expected field
    rows = split_rows(words)
    # skip anything above the 'Customer' row (headers, stray marks)
    start = next((i for i, r in enumerate(rows) if any(is_customer_anchor(w) for w in r)), 0)

    for row in rows[start:]:
        fld, value, key_tok = parse_row(row)
        if pos >= len(order):
            break
        # labels are written in a fixed order: only accept a fuzzy match at
        # or after the current position, otherwise fall back to position
        if fld is None or fld in seen or order.index(fld) < pos:
            looks_like_label = sum(c.isalpha() for c in key_tok.text) >= 2
            if not looks_like_label or (not value and order[pos] not in PRESENCE_FLAG_FIELDS):
                continue
            fld = order[pos]
        pos = order.index(fld) + 1
        seen.add(fld)
        text = " ".join(strip_punct(t.text) for t in value).strip()
        confs = [t.conf for t in value] or [key_tok.conf]
        conf = float(np.mean(confs))

        if fld == "customer_name":
            raw_name = clean_name(text)
            rec[fld] = snap_to_known(raw_name, known_customers)
            if known_customers and rec[fld] == raw_name and raw_name not in known_customers:
                warnings.append(f"customer_name: {raw_name!r} not in known customers")

        elif fld in NUMERIC_WHITELIST:
            cleaner = {"item": clean_item, "quantity": clean_quantity,
                       "price": clean_price}[fld]
            first = cleaner(text)
            y0 = min(t.y for t in row) - 8
            y1 = max(t.y + t.h for t in row) + 8
            x_end = (max(t.right for t in value) if value else
                     key_tok.right + 12 * key_tok.h) + 10
            pad = key_tok.h // 2
            boxes = [(key_tok.right + pad, y0, x_end - key_tok.right - pad, y1 - y0)]
            if value:                                               # value only
                boxes.append((value[0].x - 5, y0, x_end - value[0].x + 5, y1 - y0))
            voted, agreement = ocr_region_vote(gray, boxes, NUMERIC_WHITELIST[fld],
                                               cleaner)
            rec[fld] = voted or first
            conf = agreement if voted else conf
            # an 'x' was seen but a factor got lost: "8x4" read as "4"
            if fld == "quantity" and re.search(r"[xX×*]", text) and "*" not in rec[fld]:
                warnings.append(f"quantity: looks like 'AxB' ({text!r}) but read "
                                f"as {rec[fld]!r}; a factor may be missing")

        elif fld in BOOLEAN_FIELDS:
            b = parse_bool(strip_punct(value[-1].text)) if value else None
            if b is None:
                rb = (key_tok.x, min(t.y for t in row),
                      max(t.right for t in row) - key_tok.x, key_tok.h)
                b = detect_checkbox(binary, rb)
            if b is None and fld in PRESENCE_FLAG_FIELDS:
                b = True                            # label written => flag set
            if b is None:
                warnings.append(f"{fld}: unreadable value {text!r}")
                b = RECORD_TEMPLATE[fld]
            rec[fld] = b

        if conf < 50:
            warnings.append(f"{fld}: low OCR confidence ({conf:.0f}) on "
                            f"{' '.join(t.text for t in row)!r}")

    for fld in ("customer_name", "item", "quantity", "price"):
        if not rec[fld]:
            warnings.append(f"{fld}: not found")
    return RecordParse(rec, warnings)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def validate_date(date: str) -> str:
    """Accept DD-MM-YYYY, DD/MM/YYYY, DD.MM.YYYY or YYYY-MM-DD; return DD-MM-YYYY."""
    for fmt in ("%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(date.strip(), fmt).strftime("%d-%m-%Y")
        except ValueError:
            continue
    raise ValueError(f"Unrecognised date {date!r}; use DD-MM-YYYY.")


def create_json_from_image(image: ImageInput, date: str, *,
                           known_customers: Optional[list[str]] = None,
                           include_warnings: bool = False,
                           debug_dir: Optional[str] = None) -> dict[str, Any]:
    """Extract every customer record from an uploaded sheet image.

    Args:
        image: file path, raw uploaded bytes (e.g. ``await file.read()``),
            or a BGR ndarray.
        date:  date supplied by the user (DD-MM-YYYY, DD/MM/YYYY, YYYY-MM-DD).
        known_customers: optional customer master list; OCR'd names are
            snapped to the closest entry ("ASIE" -> "ASIF").
        include_warnings: add a ``"warnings"`` list (low confidence / missing
            fields) so a UI can ask the user to double-check those values.
        debug_dir: if set, intermediate images are written there.

    Returns:
        ``{"date_value": "20-12-2026", "date": [ {record}, ... ]}``
    """
    date_value = validate_date(date)

    # 1. OpenCV
    gray, binary = preprocess(image)
    line_mask = detect_ruled_lines(binary)
    ocr_img = erase_lines(gray, line_mask)

    # 2. Tesseract
    words = ocr_words(ocr_img)
    log.debug("OCR words: %s", " | ".join(w.text for w in words))

    # 3. Rule engine
    records: list[dict[str, Any]] = []
    all_warnings: list[dict[str, Any]] = []
    for anchored in group_by_record(words, gray.shape[1]):
        for group in split_merged_records(anchored):
            parsed = parse_record(group, ocr_img, binary, known_customers)
            if not any(parsed.record[f] for f in ("customer_name", "item", "price")):
                continue
            records.append(parsed.record)
            if parsed.warnings:
                all_warnings.append({"index": len(records) - 1,
                                     "customer_name": parsed.record["customer_name"],
                                     "issues": parsed.warnings})

    if debug_dir:
        _write_debug(debug_dir, gray, binary, line_mask, words)

    result: dict[str, Any] = {"date_value": date_value, "date": records}
    if include_warnings:
        result["warnings"] = all_warnings
    return result


def _image_label(image: ImageInput, index: int) -> str:
    """A name for an image in warnings/errors — raw upload bytes have none."""
    if isinstance(image, (str, os.PathLike)):
        return os.path.basename(os.fspath(image))
    return f"image {index + 1}"


def _dup_key(record: dict[str, Any]) -> tuple[str, ...]:
    return tuple(_norm(str(record.get(f, "")))
                 for f in ("customer_name", "item", "quantity", "price"))


def create_json_from_images(images: Iterable[ImageInput], date: str, *,
                            known_customers: Optional[list[str]] = None,
                            include_warnings: bool = False,
                            debug_dir: Optional[str] = None,
                            labels: Optional[list[str]] = None,
                            ) -> dict[str, Any]:
    """Extract records from one *or several* sheets filed under the same date.

    One day's takings may be spread over several sheets. Every image is run
    through :func:`create_json_from_image` and the records are concatenated in
    the order the images were given, producing the same structure a single
    image would - so one date always yields exactly one JSON and one workbook.

    A sheet that fails to process does **not** abort the batch and does **not**
    disappear: it is reported in ``errors``. Callers must surface that list,
    otherwise a day's records go missing silently.

    Args:
        images: paths, raw upload bytes and/or BGR ndarrays, in sheet order.
        labels: display names for ``images`` (upload bytes carry no filename);
            defaults to the basename, or "image N".

    Returns:
        ``{"date_value", "date": [records], "errors": [...]}``, plus
        ``"warnings"`` when ``include_warnings``. Warning ``index`` values
        refer to the combined record list and carry the ``source`` sheet.
    """
    date_value = validate_date(date)
    images = list(images)

    records: list[dict[str, Any]] = []
    all_warnings: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    seen: dict[tuple[str, ...], int] = {}

    for i, image in enumerate(images):
        label = labels[i] if labels and i < len(labels) else _image_label(image, i)
        try:
            one = create_json_from_image(
                image, date_value,
                known_customers=known_customers,
                include_warnings=True,
                debug_dir=os.path.join(debug_dir, f"{i:02d}") if debug_dir else None,
            )
        except Exception as e:                   # reported per sheet, not raised
            log.warning("sheet %s failed: %s", label, e)
            errors.append({"source": label, "error": str(e)})
            continue

        offset = len(records)
        for w in one.get("warnings", []):
            all_warnings.append({**w, "index": w["index"] + offset, "source": label})

        for record in one["date"]:
            key = _dup_key(record)
            first = seen.get(key)
            if first is None:
                seen[key] = len(records)
            else:
                # The same sheet photographed twice is a likely mistake, but so
                # is a genuine repeat order. Flag it; never drop it.
                all_warnings.append({
                    "index": len(records),
                    "customer_name": record["customer_name"],
                    "source": label,
                    "issues": [f"identical to row {first + 1} "
                               f"(same customer, item, quantity and price)"],
                })
            records.append(record)

    result: dict[str, Any] = {"date_value": date_value, "date": records,
                              "errors": errors}
    if include_warnings:
        result["warnings"] = all_warnings
    return result


def _write_debug(debug_dir: str, gray, binary, line_mask, words) -> None:
    os.makedirs(debug_dir, exist_ok=True)
    cv2.imwrite(os.path.join(debug_dir, "1_gray.png"), gray)
    cv2.imwrite(os.path.join(debug_dir, "2_binary.png"), binary)
    cv2.imwrite(os.path.join(debug_dir, "3_lines.png"), line_mask)
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    for w in words:
        color = (0, 0, 255) if is_customer_anchor(w) else (0, 160, 0)
        cv2.rectangle(vis, (w.x, w.y), (w.right, w.y + w.h), color, 2)
    cv2.imwrite(os.path.join(debug_dir, "4_words.png"), vis)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main() -> None:
    ap = argparse.ArgumentParser(description="Sales sheet images -> JSON [-> Excel]")
    ap.add_argument("images", nargs="+",
                    help="one or more sheets for the same date")
    ap.add_argument("date", help="DD-MM-YYYY")
    ap.add_argument("--customers", help="comma-separated known customer names")
    ap.add_argument("--warnings", action="store_true",
                    help="include low-confidence / missing-field warnings")
    ap.add_argument("--excel", metavar="DIR", nargs="?", const="output",
                    help="also write DIR/<date>.xlsx (default dir: output)")
    ap.add_argument("--debug-dir", help="write intermediate images here")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(message)s")
    logging.getLogger("pytesseract").setLevel(logging.WARNING)
    known = [c.strip() for c in args.customers.split(",")] if args.customers else None
    out = create_json_from_images(args.images, args.date,
                                  known_customers=known,
                                  include_warnings=args.warnings,
                                  debug_dir=args.debug_dir)
    print(json.dumps(out, indent=2, ensure_ascii=False))
    for err in out["errors"]:
        print(f"WARNING: {err['source']} was skipped: {err['error']}",
              file=sys.stderr)
    if args.excel:
        from src.excel import generate_excel_from_json
        print(f"Excel: {generate_excel_from_json(out, args.excel)}", file=sys.stderr)


if __name__ == "__main__":
    main()