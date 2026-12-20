"""
excel.py
========

Write the workbook for one day's sheets.

The filename is the date the user typed, the column headers are the record
keys, and every record becomes one row - in the order the sheets were
uploaded. Column order comes from ``RECORD_TEMPLATE`` in :mod:`src.service`,
so adding a field there is enough to make it appear here.

    from src.service import create_json_from_images
    from src.excel import generate_excel_from_json

    data = create_json_from_images(paths, "20-12-2026", include_warnings=True)
    path = generate_excel_from_json(data, "output")
"""

from __future__ import annotations

import os
from typing import Any, Optional

import pandas as pd

from src.service import RECORD_TEMPLATE

COLUMNS: list[str] = list(RECORD_TEMPLATE)

# Excel forbids these in a sheet/file name. A validated DD-MM-YYYY date has
# none of them, but the date is user input and reaches the filesystem.
_ILLEGAL = '[]:*?/\\'


def _safe_name(date_value: str) -> str:
    return "".join("-" if c in _ILLEGAL else c for c in date_value).strip() or "sheet"


def _autofit(worksheet) -> None:
    for column_cells in worksheet.columns:
        longest = max(len(str(cell.value if cell.value is not None else ""))
                      for cell in column_cells)
        letter = column_cells[0].column_letter
        worksheet.column_dimensions[letter].width = min(longest + 4, 50)
    worksheet.freeze_panes = "A2"
    worksheet.auto_filter.ref = worksheet.dimensions


def generate_excel_from_json(data: dict[str, Any],
                             out_dir: str = "output",
                             *,
                             warnings_sheet: bool = True,
                             filename: Optional[str] = None) -> str:
    """Turn the pipeline's JSON into ``<out_dir>/<date>.xlsx``.

    Args:
        data: the result of ``create_json_from_image(s)`` -
            ``{"date_value", "date": [records], ...}``.
        warnings_sheet: add a second sheet listing the values the pipeline was
            unsure about, so the user can check them against the paper.
            Omitted when there are no warnings.

    Returns:
        The path written.

    Raises:
        ValueError: no records to write - writing an empty workbook named
            after the date would look like a day with no sales.
    """
    try:
        date_value = data["date_value"]
        records = data["date"]
    except (TypeError, KeyError) as e:
        raise ValueError("Expected pipeline JSON with 'date_value' and 'date' "
                         "keys.") from e

    if not records:
        raise ValueError(f"No customer records were found for {date_value}.")

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename or f"{_safe_name(date_value)}.xlsx")

    # reindex: a record missing a key still gets its column, in COLUMNS order
    frame = pd.DataFrame(records).reindex(columns=COLUMNS)

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        frame.to_excel(writer, index=False, sheet_name="Customers")
        _autofit(writer.sheets["Customers"])

        warnings = data.get("warnings") or []
        if warnings_sheet and warnings:
            rows = [{
                # +2: 1-based, and row 1 is the header - matches what the user
                # sees in the Customers sheet.
                "row": w.get("index", 0) + 2,
                "sheet": w.get("source", ""),
                "customer_name": w.get("customer_name", ""),
                "issue": issue,
            } for w in warnings for issue in w.get("issues", [])]
            if rows:
                pd.DataFrame(rows).to_excel(writer, index=False,
                                            sheet_name="Check these")
                _autofit(writer.sheets["Check these"])

    return path
