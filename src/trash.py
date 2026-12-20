
import os
import json
import mimetypes
from pathlib import Path
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv
from google import genai
from google.genai import types


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file")

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-2.5-flash"

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

EXPECTED_FIELDS = [
    "customer_name",
    "item",
    "quantity",
    "price",
    "type_of_payment",
    "rr",
    "GST",
    "complaint"
]


# --------------------------------------------------
# HELPER: CONVERT BOOLEAN VALUES
# --------------------------------------------------

def convert_boolean(value):
    """
    Convert model output into Python boolean.
    Unknown values default to False.
    """

    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        value = value.strip().lower()

        if value in ["true", "yes", "1", "paid"]:
            return True

        if value in ["false", "no", "0", "unpaid"]:
            return False

    return False


# --------------------------------------------------
# FUNCTION 1: SCAN IMAGE AND GENERATE JSON
# --------------------------------------------------

def scan_image_and_generate_json(image_path, entered_date):

    image_path = Path(image_path)

    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    # Validate date
    try:
        date_obj = datetime.strptime(
            entered_date, "%Y-%m-%d"
        )
    except ValueError:
        raise ValueError(
            "Date must be in YYYY-MM-DD format"
        )

    date_key = date_obj.strftime("%Y-%m-%d")

    # Detect image type
    mime_type, _ = mimetypes.guess_type(str(image_path))

    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError("Unsupported image format")

    # Read image
    with open(image_path, "rb") as image_file:
        image_bytes = image_file.read()

    image_part = types.Part.from_bytes(
        data=image_bytes,
        mime_type=mime_type
    )

    # Prompt for Gemini Vision
    prompt = """
    You are an expert document and receipt data extraction system.

    Analyze the provided image and extract every customer record.

    Return ONLY a valid JSON array.

    Each array element must contain these fields:

    {
        "customer_name": "",
        "item": "",
        "quantity": "",
        "price": "",
        "type_of_payment": false,
        "rr": false,
        "GST": "",
        "complaint": ""
    }

    EXTRACTION RULES:

    1. Extract every customer record visible in the image.
    2. Do not invent or assume missing information.
    3. If a text field is missing or unreadable, return "".
    4. type_of_payment must be a boolean.
    5. rr must be a boolean.
    6. For boolean fields:
       - true if clearly marked, selected or indicated as yes.
       - false if clearly unmarked or indicated as no.
       - If uncertain, use false.
    7. Keep quantity and price as strings.
    8. Preserve the original meaning of customer complaints.
    9. GST must be a string.
    10. Do not include markdown or explanations.
    11. Do not include the date in individual customer records.
    12. Return [] if no customer records can be identified.

    Return only the JSON array.
    """

    print("\nScanning image using Gemini Vision...")

    response = client.models.generate_content(
        model=MODEL,
        contents=[
            prompt,
            image_part
        ],
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.1
        )
    )

    # Parse model response
    try:
        extracted_data = json.loads(response.text)
    except (json.JSONDecodeError, TypeError):
        raise ValueError(
            f"Gemini returned invalid JSON:\n{response.text}"
        )

    if not isinstance(extracted_data, list):
        raise ValueError("Expected a JSON array from Gemini")

    # Validate and normalize records
    customers = []

    for index, record in enumerate(extracted_data, start=1):

        if not isinstance(record, dict):
            raise ValueError(
                f"Invalid customer record at position {index}"
            )

        customer = {}

        for field in EXPECTED_FIELDS:

            value = record.get(field, "")

            if field in ["type_of_payment", "rr"]:
                customer[field] = convert_boolean(value)
            else:
                customer[field] = (
                    str(value).strip()
                    if value is not None else ""
                )

        customers.append(customer)

    # Build final JSON structure
    final_json = {
        date_key: customers
    }

    print("\nJSON generated successfully!")

    return final_json


# --------------------------------------------------
# FUNCTION 2: GENERATE EXCEL FROM JSON
# --------------------------------------------------

def generate_excel_from_json(json_data):

    if not isinstance(json_data, dict) or len(json_data) != 1:
        raise ValueError("Invalid JSON structure")

    date_key = next(iter(json_data))

    customers = json_data[date_key]

    if not customers:
        raise ValueError("No customer records found")

    # Convert JSON records into DataFrame
    df = pd.DataFrame(
        customers,
        columns=EXPECTED_FIELDS
    )

    # Generate filename using date
    excel_filename = f"{date_key}.xlsx"

    excel_path = OUTPUT_DIR / excel_filename

    # Create Excel
    with pd.ExcelWriter(
        excel_path,
        engine="openpyxl"
    ) as writer:

        df.to_excel(
            writer,
            index=False,
            sheet_name="Customers"
        )

        worksheet = writer.sheets["Customers"]

        # Automatically adjust column widths
        for column_cells in worksheet.columns:

            max_length = max(
                len(str(cell.value or ""))
                for cell in column_cells
            )

            column_letter = column_cells[0].column_letter

            worksheet.column_dimensions[
                column_letter
            ].width = min(max_length + 4, 50)

        # Freeze header row
        worksheet.freeze_panes = "A2"

        # Add filters
        worksheet.auto_filter.ref = worksheet.dimensions

    print(f"\nExcel generated successfully: {excel_path}")

    return excel_path


# --------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------

def main():

    print("=" * 50)
    print("       IMAGE TO JSON TO EXCEL")
    print("=" * 50)

    # User inputs
    image_path = input(
        "\nEnter image path: "
    ).strip().strip('"')

    entered_date = input(
        "Enter date (YYYY-MM-DD): "
    ).strip()

    try:

        # Step 1: Extract image data
        json_data = scan_image_and_generate_json(
            image_path,
            entered_date
        )

        # Display JSON
        print("\n========== GENERATED JSON ==========\n")

        print(
            json.dumps(
                json_data,
                indent=4,
                ensure_ascii=False
            )
        )

        # Step 2: Save JSON
        date_key = next(iter(json_data))

        json_path = OUTPUT_DIR / f"{date_key}.json"

        with open(
            json_path,
            "w",
            encoding="utf-8"
        ) as json_file:

            json.dump(
                json_data,
                json_file,
                indent=4,
                ensure_ascii=False
            )

        print(f"\nJSON saved: {json_path}")

        # Step 3: Generate Excel
        excel_path = generate_excel_from_json(
            json_data
        )

        print("\n========== COMPLETED ==========")
        print(f"JSON : {json_path}")
        print(f"Excel: {excel_path}")

    except Exception as error:

        print(f"\nERROR: {error}")


if __name__ == "__main__":
    main()
