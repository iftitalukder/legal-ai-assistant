# Legal AI Assistant - Pearson Specter Litt

An AI-powered pipeline that ingests messy legal documents, extracts structured data, generates grounded draft outputs, and improves over time from operator edits.

---

## Architecture Overview

```text
PDF/Image -> Document Processor -> ChromaDB Vector Store
                                |
                                v
Query -> Retriever -> Retrieved Evidence -> Gemini 2.5 Flash -> Draft
                                                            |
                                                            v
Operator Edits -> Pattern Learner -> Better Future Drafts
```

### Components

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Document Processing | PyMuPDF + Tesseract OCR | Extract text from PDFs including scanned/noisy files |
| Vector Store | ChromaDB + sentence-transformers | Store and retrieve relevant document chunks |
| Draft Generation | Gemini 2.5 Flash | Generate grounded legal drafts from evidence |
| Improvement Loop | Gemini 2.5 Flash | Extract reusable patterns from operator edits |
| API | FastAPI | RESTful endpoints for the full pipeline |

---

## Setup Instructions

### Prerequisites

- Python 3.10+
- Tesseract OCR
- Gemini API key (Google AI Studio)

### 1. Install System Dependencies

```bash
sudo apt update
sudo apt install tesseract-ocr libtesseract-dev -y
```

### 2. Clone and Set Up Environment

```bash
git clone <your-repo-url>
cd legal-ai-assistant
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Create a `.env` file:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

### 4. Run the API

```bash
uvicorn main:app --reload
```

Visit `http://localhost:8000/docs` for the interactive API.

---

## Usage

### Step 1 - Upload a Document

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@samples/sample_case.pdf"
```

### Step 2 - Generate a Draft

```bash
curl -X POST http://localhost:8000/draft \
  -H "Content-Type: application/json" \
  -d '{"query": "Summarize the key facts, parties, and damages in this case"}'
```

### Step 3 - Submit Operator Edit

```bash
curl -X POST http://localhost:8000/edit \
  -H "Content-Type: application/json" \
  -d '{
    "original_draft": "...",
    "edited_draft": "...",
    "context": "Case PSL-2024-0042"
  }'
```

### Step 4 - View Learned Patterns

```bash
curl http://localhost:8000/patterns
```

---

## Assumptions and Tradeoffs

### Document Processing

- PyMuPDF handles computer-generated PDFs with high accuracy via direct text extraction
- Tesseract OCR handles scanned/image-based PDFs with 2x zoom upscaling for better accuracy
- **Known limitation:** Tesseract performs poorly on handwritten documents. In production, Google Vision API or Azure Document Intelligence would replace Tesseract for handwritten inputs

### Retrieval

- Uses `all-MiniLM-L6-v2` sentence-transformers for local embeddings - fast, free, no API calls
- ChromaDB provides persistent vector storage with cosine similarity search
- Chunks use 300-word windows with 50-word overlap to preserve context across boundaries

### Draft Generation

- Temperature set to 0.2 for consistency and factual accuracy
- Strict grounding prompt prevents hallucination - all claims must trace to evidence
- Draft output type: internal case fact summary (extensible to other formats)

### Improvement Loop

- Gemini analyzes diffs between original and edited drafts to extract structural, style, content, and tone patterns
- Patterns persist across sessions in `data/learned_patterns.json`
- Deduplication ensures hints don't repeat across sessions
- Simulated operator edits demonstrate the loop working end-to-end

---

## Evaluation Approach

### Document Processing

- Tested on computer-generated PDF: direct extraction produces clean structured output
- OCR fallback triggers automatically when direct extraction yields < 50 characters
- Structured field extraction tested for dates, case numbers, and amounts

### Retrieval Quality

- Cosine similarity search returns most semantically relevant chunks
- Evidence source and chunk index logged with every draft for full traceability
- Tested with queries about parties, damages, and timeline - all return correct evidence

### Draft Quality

- Before improvement loop: bullet-point markdown summary
- After improvement loop: formal legal memorandum with all-caps headings, flowing prose, confidentiality header
- Every claim in the draft traces directly to indexed evidence

### Improvement Loop

- Single edit session extracted 7 distinct patterns across structure, style, content, and tone categories
- Subsequent drafts demonstrably adopt learned patterns without being explicitly prompted

---

## Sample Input / Output

### Input

`samples/sample_case.pdf` - a legal case summary for Harrington Global Corp v. Nexus Financial Ltd

### Output (before learning)

Bullet-point markdown summary with basic facts

### Output (after learning from one operator edit)

Formal internal memorandum with:

- CONFIDENTIAL header
- All-caps section headings
- Flowing prose instead of bullet points
- Precise legal terminology
- CONTEXT section with case identifier

---

## Known Limitations and Future Improvements

- Handwriting recognition would benefit from Google Vision API
- Multi-document retrieval could use re-ranking, such as Cohere rerank
- Pattern storage could use a vector DB instead of JSON for semantic deduplication
- A simple UI would make operator edit capture more natural
