# Legal AI Assistant — Pearson Specter Litt

An AI-powered pipeline that ingests messy legal documents, extracts structured data, generates grounded draft outputs, and improves over time from operator edits.

---

## Architecture Overview

```
PDF/Image → Document Processor → ChromaDB Vector Store
                                          ↓
              Query → Retriever → Retrieved Evidence → Gemini 2.5 Flash → Draft
                                                                              ↓
                                                          Operator Edits → Pattern Learner → Better Future Drafts
```

### Components

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Document Processing | PyMuPDF + Google Vision + EasyOCR | Extract text from all PDF types |
| OCR Correction | Gemini 2.5 Flash | Fix garbled OCR output using LLM |
| Vector Store | ChromaDB + sentence-transformers | Semantic search over document chunks |
| Draft Generation | Gemini 2.5 Flash | Generate grounded legal drafts from evidence |
| Improvement Loop | Gemini 2.5 Flash + difflib | Extract reusable patterns from operator edits |
| API | FastAPI | RESTful endpoints for full pipeline |
| UI | HTML/JS | Single-page interface for upload, draft, and edit |

---

## Setup Instructions

### Prerequisites
- Python 3.10+
- Tesseract OCR
- Gemini API key from Google AI Studio
- Google Cloud Vision API key (recommended for handwritten docs)

### 1. Install System Dependencies

```bash
sudo apt update
sudo apt install tesseract-ocr libtesseract-dev -y
```

### 2. Clone and Set Up Environment

```bash
git clone https://github.com/iftitalukder/legal-ai-assistant.git
cd legal-ai-assistant
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file in the project root:

```
GEMINI_API_KEY=your_gemini_api_key_here
GOOGLE_APPLICATION_CREDENTIALS=/path/to/google_vision_key.json
```

### 4. Run the API

```bash
uvicorn main:app --reload
```

- UI: http://localhost:8000
- Swagger API docs: http://localhost:8000/docs

---

## Usage

### Via UI (Recommended)

1. Open http://localhost:8000
2. Upload any PDF — computer generated, scanned, or handwritten
3. Click **Generate Grounded Draft**
4. Edit the draft in Step 3
5. Click **Learn from My Edit** — system learns your preferences for future drafts

### Via API

**Upload a document:**
```bash
curl -X POST http://localhost:8000/upload -F "file=@samples/sample_case.pdf"
```

**Generate a draft:**
```bash
curl -X POST http://localhost:8000/draft \
  -H "Content-Type: application/json" \
  -d '{"query": "Summarize the key facts, parties, and damages in this case"}'
```

**Submit operator edit:**
```bash
curl -X POST http://localhost:8000/edit \
  -H "Content-Type: application/json" \
  -d '{
    "original_draft": "...",
    "edited_draft": "...",
    "context": "Case PSL-2024-0042"
  }'
```

**View learned patterns:**
```bash
curl http://localhost:8000/patterns
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | / | UI |
| GET | /health | Health check |
| POST | /upload | Upload and process PDF |
| POST | /draft | Generate grounded draft |
| POST | /edit | Submit operator edit |
| GET | /patterns | View learned style patterns |
| GET | /edit-history | View all edit sessions |
| GET | /docs | Swagger UI |

---

## Sample Inputs and Outputs

### Input 1 — Computer Generated PDF
**File:** `samples/sample_case.pdf`

Extracted fields:
- Parties: Harrington Global Corp (Plaintiff), Nexus Financial Ltd (Defendant)
- Amounts: $250,000 (contract), $180,000 (damages)
- Dates: January 10 2024, February 28 2024, March 15 2024
- Case Number: PSL-2024-0042
- Extraction method: `direct`

### Input 2 — Real Handwritten PDF
**File:** `samples/doc-normal.pdf`

Pipeline: Google Vision OCR → Gemini LLM correction → Structured extraction

Extracted fields:
- Parties: Abu bakars (Plaintiff)
- Amounts: $1,200/month, $5,000 damages
- Case Number: HW-2024-015
- Extraction method: `google_vision`

### Input 3 — Very Messy Blurry PDF
**File:** `samples/very-messy.pdf`

Pipeline: Meaningfulness check fails → Google Vision OCR → LLM correction
- Extraction method: `google_vision`

---

### Draft Output — BEFORE Operator Edit

```
Case Fact Summary

Parties
Plaintiff: Harrington Global Corp
Defendant: Nexus Financial Ltd

Key Facts
Contract Date: January 10, 2024
Contract Value: $250,000
Breach Date: February 28, 2024

Damages
Damages Suffered: $180,000
Relief Sought: $180,000 plus legal fees
```

### Draft Output — AFTER Learning from Operator Edits

```
TO: Internal File
FROM: Legal Assistant
DATE: March 15, 2024
RE: Case Fact Summary - Harrington Global Corp v. Nexus Financial Ltd (PSL-2024-0042)

I. Parties
The Plaintiff in this matter is Harrington Global Corp.
The Defendant is Nexus Financial Ltd.

II. Key Facts
On January 10, 2024, Harrington Global Corp entered into a contract with
Nexus Financial Ltd for consulting services valued at $250,000. Nexus Financial
Ltd failed to deliver the agreed milestones by February 28, 2024.

III. Damages and Relief Sought
Harrington Global Corp suffered damages estimated at $180,000. The Plaintiff
seeks $180,000 in compensatory damages plus legal fees.
```

The improvement loop transformed bullet points into a formal legal memorandum
with flowing prose, correct dates sourced from evidence, and precise legal
structure — demonstrating real learning from operator edits.

---

## Assumptions and Tradeoffs

### Document Processing
- PyMuPDF handles computer-generated PDFs via direct text extraction
- A meaningfulness check detects garbled text and triggers OCR automatically
- Google Vision OCR handles scanned and handwritten documents with high accuracy
- Gemini LLM post-correction fixes garbled OCR output while preserving all facts
- EasyOCR serves as fallback if Google Vision billing is not enabled
- Tesseract is the final fallback — always available locally

### Retrieval
- Uses `all-MiniLM-L6-v2` sentence-transformers for local embeddings — free, no API needed
- ChromaDB provides persistent vector storage with cosine similarity search
- Chunks use 300-word windows with 50-word overlap to preserve context across boundaries
- Duplicate indexing prevention built in

### Draft Generation
- Temperature set to 0.2 for factual consistency
- Strict grounding prompt prevents hallucination
- Dates in output sourced only from evidence — never invented
- Plain text only output — no markdown formatting
- No token limit — handles documents of any length

### Improvement Loop
- Real unified diff computed between original and edited drafts using difflib
- Gemini extracts structural, style, content, and tone patterns from the diff
- Patterns persist across sessions in `data/learned_patterns.json`
- Deduplication prevents repeated hints
- Style hints injected into every subsequent generation prompt

---

## Known Limitations and Future Improvements

- Handwriting recognition accuracy depends on scan quality and handwriting clarity
- For production, a re-ranking layer such as Cohere rerank would improve retrieval precision
- Pattern storage could use a vector database for semantic deduplication of hints
- Docker setup would simplify deployment across environments
- Unit and integration tests would improve reliability guarantees
- Multi-page document chunking could be improved with semantic boundary detection

Screenshot showing the UI and output we get...
<img width="1920" height="1080" alt="first" src="https://github.com/user-attachments/assets/15a7c28d-9353-492c-aba5-5836420146ee" />


<img width="1920" height="1080" alt="result1" src="https://github.com/user-attachments/assets/017323f2-a185-4eb3-b867-e56ca30bc84b" />

<img width="1920" height="1080" alt="result2" src="https://github.com/user-attachments/assets/633464b1-2422-4872-b985-54aaf40378ce" />







