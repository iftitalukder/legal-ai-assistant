import fitz  # PyMuPDF
import pytesseract
import easyocr
from PIL import Image, ImageFilter, ImageEnhance
import io
import os
import json
import logging
import re
import numpy as np
from pathlib import Path
from google.cloud import vision

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class DocumentProcessor:
    def __init__(self, output_dir="data/processed"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Set Google Vision credentials
        creds_path = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
        if creds_path:
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = creds_path

        # Try Google Vision first
        try:
            self.vision_client = vision.ImageAnnotatorClient()
            self.use_google_vision = True
            logger.info("Google Vision API initialized successfully.")
        except Exception as e:
            logger.warning(f"Google Vision unavailable: {e}. Will use EasyOCR.")
            self.use_google_vision = False

        # Initialize EasyOCR as primary fallback
        try:
            self.easy_reader = easyocr.Reader(['en'], verbose=False)
            self.use_easyocr = True
            logger.info("EasyOCR initialized successfully.")
        except Exception as e:
            logger.warning(f"EasyOCR unavailable: {e}. Will use Tesseract.")
            self.use_easyocr = False

    def extract_text_from_pdf(self, pdf_path: str) -> dict:
        """
        Handles computer-generated, scanned, and handwritten PDFs.
        Priority: Direct extraction → Google Vision → EasyOCR → Tesseract
        """
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info(f"Processing: {pdf_path.name}")

        result = {
            "filename": pdf_path.name,
            "pages": [],
            "full_text": "",
            "extraction_method": "",
            "structured_fields": {}
        }

        try:
            doc = fitz.open(str(pdf_path))
        except Exception as e:
            raise ValueError(f"Could not open PDF: {e}")

        all_text = []
        methods_used = set()

        for page_num, page in enumerate(doc):
            text = page.get_text().strip()

            if len(text) > 500 and self._is_meaningful_text(text):
                method = "direct"
                logger.info(f"Page {page_num + 1}: direct extraction ({len(text)} chars)")
            else:
                # Try OCR in priority order
                if self.use_google_vision:
                    text, method = self._ocr_google_vision(page)
                    if not text:
                        text, method = self._ocr_easyocr(page)
                else:
                    text, method = self._ocr_easyocr(page)

                # Apply LLM correction on OCR output
                if text and len(text) > 20:
                    text = self._correct_ocr_text(text, "legal document")
                logger.info(f"Page {page_num + 1}: OCR via {method} + LLM correction ({len(text)} chars)")

            methods_used.add(method)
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
        result["extraction_method"] = ", ".join(methods_used)
        result["structured_fields"] = self._extract_structured_fields(result["full_text"])

        self._save_result(result, pdf_path.stem)
        logger.info(f"Extraction complete: {pdf_path.name} ({len(result['full_text'])} total chars)")

        return result

    def _is_meaningful_text(self, text: str) -> bool:
        """Check if extracted text is actually readable, not garbled."""
        if not text:
            return False
        words = text.split()
        if len(words) < 5:
            return False
        # Must have enough readable characters
        readable = sum(1 for c in text if c.isalnum() or c.isspace())
        ratio = readable / len(text)
        if ratio < 0.75:
            return False
        # Average word length must be reasonable (real words are 2-12 chars)
        avg_word_len = sum(len(w) for w in words) / len(words)
        if avg_word_len < 2 or avg_word_len > 15:
            return False
        # Must have at least some words longer than 2 chars
        real_words = [w for w in words if len(w) > 2]
        if len(real_words) < 5:
            return False
        return True

    def _ocr_google_vision(self, page) -> tuple:
        """Use Google Vision API — best for handwritten and scanned docs."""
        try:
            mat = fitz.Matrix(2, 2)
            pix = page.get_pixmap(matrix=mat)
            img_bytes = pix.tobytes("png")
            image = vision.Image(content=img_bytes)
            response = self.vision_client.document_text_detection(image=image)
            if response.error.message:
                raise RuntimeError(f"Google Vision error: {response.error.message}")
            text = response.full_text_annotation.text
            return (text.strip() if text else "", "google_vision")
        except Exception as e:
            logger.warning(f"Google Vision failed: {e}. Falling back to EasyOCR.")
            return ("", "google_vision_failed")

    def _ocr_easyocr(self, page) -> tuple:
        """Use EasyOCR — free, local, good accuracy on messy docs."""
        try:
            mat = fitz.Matrix(2, 2)
            pix = page.get_pixmap(matrix=mat)
            img_bytes = pix.tobytes("png")
            img_array = np.frombuffer(img_bytes, dtype=np.uint8)

            # EasyOCR reads from numpy array via PIL
            image = Image.open(io.BytesIO(img_bytes))

            # Preprocess for better OCR accuracy
            image = image.convert("L")  # Grayscale
            enhancer = ImageEnhance.Contrast(image)
            image = enhancer.enhance(2.0)
            image = image.filter(ImageFilter.SHARPEN)

            img_np = np.array(image)
            results = self.easy_reader.readtext(img_np, detail=0, paragraph=True)
            text = "\n".join(results)
            return (text.strip(), "easyocr")
        except Exception as e:
            logger.warning(f"EasyOCR failed: {e}. Falling back to Tesseract.")
            return self._ocr_tesseract(page)

    def _ocr_tesseract(self, page) -> tuple:
        """Last resort fallback OCR using Tesseract."""
        try:
            mat = fitz.Matrix(2, 2)
            pix = page.get_pixmap(matrix=mat)
            img_data = pix.tobytes("png")
            image = Image.open(io.BytesIO(img_data))
            text = pytesseract.image_to_string(image).strip()
            return (text, "tesseract")
        except Exception as e:
            logger.error(f"Tesseract OCR failed: {e}")
            return ("", "failed")


    def _correct_ocr_text(self, text: str, context_hint: str = "legal document") -> str:
        """
        Use Gemini to fix OCR errors in extracted text.
        Preserves all facts, only fixes garbled words.
        """
        try:
            from google import genai
            from google.genai import types
            import os
            from dotenv import load_dotenv
            load_dotenv()

            client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

            prompt = f"""You are correcting OCR errors in a scanned {context_hint}.

OCR OUTPUT (may contain errors):
{text}

Fix obvious OCR mistakes like:
- "Natice" -> "Notice"
- "Plairbisf" -> "Plaintiff"
- "bigncd" -> "signed"
- "Aareerneni" -> "Agreement"
- Broken words split across lines
- Missing spaces or merged words

STRICT RULES:
- Return the COMPLETE corrected text, every single line
- Do NOT truncate or summarize
- Do NOT add any new information
- Do NOT change names, dates, amounts, or case numbers
- Only fix clearly garbled OCR words
- Keep the same structure and layout
- Return only the corrected text, nothing else"""

            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    max_output_tokens=8192,
                )
            )
            corrected = response.text.strip()
            logger.info(f"OCR correction applied: {len(text)} -> {len(corrected)} chars")
            return corrected
        except Exception as e:
            logger.warning(f"OCR correction failed: {e}. Using raw OCR text.")
            return text
    def _extract_structured_fields(self, text: str) -> dict:
        """Extract common legal document fields using regex."""
        fields = {
            "dates": [],
            "case_numbers": [],
            "parties": [],
            "amounts": []
        }
        try:
            date_pattern = r'\b(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}|\w+ \d{1,2},? \d{4})\b'
            fields["dates"] = list(set(re.findall(date_pattern, text)))[:10]

            case_pattern = r'\b([A-Z]{2,}-\d{4,}|Case\s*No\.?\s*[\w\-]+)\b'
            fields["case_numbers"] = list(set(re.findall(case_pattern, text)))[:5]

            amount_pattern = r'\$[\d,]+(?:\.\d{2})?'
            fields["amounts"] = list(set(re.findall(amount_pattern, text)))[:10]

            party_pattern = r'(?:Plaintiff|Defendant|Petitioner|Respondent|Claimant)[\s=:]+([A-Z][a-zA-Z\s\.]{2,30}?)\s*(?:\n|$|\.|,)'
            raw_parties = re.findall(party_pattern, text, re.IGNORECASE)
            noise_words = {'failed', 'seeks', 'filed', 'claims', 'states', 'alleges',
                           'requests', 'demands', 'to', 'the', 'a', 'an', 'did', 'has'}
            clean_parties = []
            for p in raw_parties:
                p = p.strip()
                words = p.lower().split()
                if len(words) >= 1 and words[0] not in noise_words and len(p) > 3:
                    clean_parties.append(p)
            fields["parties"] = list(set(clean_parties))[:6]

        except Exception as e:
            logger.error(f"Field extraction error: {e}")

        return fields

    def _save_result(self, result: dict, stem: str):
        """Save extracted result as JSON."""
        try:
            out_path = self.output_dir / f"{stem}_extracted.json"
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            logger.info(f"Saved extracted data to {out_path}")
        except Exception as e:
            logger.error(f"Failed to save result: {e}")

    def process_folder(self, folder_path: str) -> list:
        """Process all PDFs in a folder."""
        folder = Path(folder_path)
        if not folder.exists():
            raise FileNotFoundError(f"Folder not found: {folder_path}")

        results = []
        pdf_files = list(folder.glob("*.pdf"))

        if not pdf_files:
            logger.warning(f"No PDF files found in {folder_path}")
            return results

        for pdf_file in pdf_files:
            try:
                result = self.extract_text_from_pdf(str(pdf_file))
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to process {pdf_file.name}: {e}")

        return results
