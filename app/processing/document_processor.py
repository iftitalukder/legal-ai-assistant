import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io
import os
import json
from pathlib import Path

class DocumentProcessor:
    def __init__(self, output_dir="data/processed"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def extract_text_from_pdf(self, pdf_path: str) -> dict:
        """
        Handles both text-based and scanned PDFs.
        Returns structured extraction result.
        """
        pdf_path = Path(pdf_path)
        result = {
            "filename": pdf_path.name,
            "pages": [],
            "full_text": "",
            "extraction_method": "",
            "structured_fields": {}
        }

        doc = fitz.open(str(pdf_path))
        all_text = []

        for page_num, page in enumerate(doc):
            # Try direct text extraction first
            text = page.get_text().strip()

            if len(text) > 50:
                # Good quality text extraction
                method = "direct"
            else:
                # Fallback to OCR for scanned pages
                text = self._ocr_page(page)
                method = "ocr"

            page_data = {
                "page_number": page_num + 1,
                "text": text,
                "method": method,
                "char_count": len(text)
            }

            result["pages"].append(page_data)
            all_text.append(text)

        doc.close()

        result["full_text"] = "\n\n".join(all_text)
        result["extraction_method"] = "mixed"
        result["structured_fields"] = self._extract_structured_fields(result["full_text"])

        # Save to processed folder
        self._save_result(result, pdf_path.stem)

        return result

    def _ocr_page(self, page) -> str:
        """Convert page to image and run OCR."""
        mat = fitz.Matrix(2, 2)  # 2x zoom for better OCR accuracy
        pix = page.get_pixmap(matrix=mat)
        img_data = pix.tobytes("png")
        image = Image.open(io.BytesIO(img_data))
        text = pytesseract.image_to_string(image)
        return text.strip()

    def _extract_structured_fields(self, text: str) -> dict:
        """
        Extract common legal document fields.
        Simple pattern-based extraction.
        """
        import re

        fields = {
            "dates": [],
            "case_numbers": [],
            "parties": [],
            "amounts": []
        }

        # Dates
        date_pattern = r'\b(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}|\w+ \d{1,2},? \d{4})\b'
        fields["dates"] = list(set(re.findall(date_pattern, text)))[:10]

        # Case numbers
        case_pattern = r'\b([A-Z]{2,}-\d{4,}|Case\s*No\.?\s*[\w\-]+)\b'
        fields["case_numbers"] = list(set(re.findall(case_pattern, text)))[:5]

        # Dollar amounts
        amount_pattern = r'\$[\d,]+(?:\.\d{2})?'
        fields["amounts"] = list(set(re.findall(amount_pattern, text)))[:10]

        return fields

    def _save_result(self, result: dict, stem: str):
        """Save extracted result as JSON."""
        out_path = self.output_dir / f"{stem}_extracted.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"Saved extracted data to {out_path}")

    def process_folder(self, folder_path: str) -> list:
        """Process all PDFs in a folder."""
        folder = Path(folder_path)
        results = []
        for pdf_file in folder.glob("*.pdf"):
            print(f"Processing: {pdf_file.name}")
            result = self.extract_text_from_pdf(str(pdf_file))
            results.append(result)
        return results