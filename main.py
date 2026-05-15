from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import shutil
import os
from pathlib import Path

from app.processing.document_processor import DocumentProcessor
from app.retrieval.retriever import DocumentRetriever
from app.generation.draft_generator import DraftGenerator
from app.improvement.edit_learner import EditLearner

app = FastAPI(
    title="Legal AI Assistant - Pearson Specter Litt",
    description="Ingest legal documents, extract structured data, generate grounded drafts, and improve from operator edits.",
    version="1.0.0"
)

# Initialize components
processor = DocumentProcessor()
retriever = DocumentRetriever()
generator = DraftGenerator()
learner = EditLearner()

UPLOAD_DIR = Path("data/raw")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# --- Request/Response Models ---

class DraftRequest(BaseModel):
    query: str
    top_k: int = 5
    use_learned_style: bool = True

class EditFeedback(BaseModel):
    original_draft: str
    edited_draft: str
    context: str = ""


# --- Endpoints ---

@app.get("/")
def root():
    return {
        "service": "Legal AI Assistant",
        "firm": "Pearson Specter Litt",
        "status": "running",
        "endpoints": [
            "POST /upload — upload a PDF",
            "POST /draft — generate a grounded draft",
            "POST /edit — submit operator edit to improve future drafts",
            "GET  /patterns — view learned patterns",
            "GET  /health — health check"
        ]
    }

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a legal PDF document."""
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    save_path = UPLOAD_DIR / file.filename
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    # Process and index
    result = processor.extract_text_from_pdf(str(save_path))
    retriever.index_document(result)

    return {
        "status": "success",
        "filename": file.filename,
        "pages": len(result["pages"]),
        "extraction_methods": list(set(p["method"] for p in result["pages"])),
        "structured_fields": result["structured_fields"],
        "char_count": len(result["full_text"])
    }

@app.post("/draft")
def generate_draft(request: DraftRequest):
    """Generate a grounded legal draft from indexed documents."""
    hits = retriever.retrieve(request.query, top_k=request.top_k)

    if not hits:
        raise HTTPException(
            status_code=404,
            detail="No documents indexed yet. Upload documents first via /upload."
        )

    style_hints = []
    if request.use_learned_style:
        style_hints = learner.get_style_hints()

    output = generator.generate_draft(
        query=request.query,
        retrieved_chunks=hits,
        style_hints=style_hints
    )

    return {
        "draft": output["draft"],
        "query": request.query,
        "style_hints_applied": style_hints,
        "evidence": [
            {
                "source": e["source"],
                "chunk_index": e["chunk_index"],
                "relevance_distance": round(e["distance"], 4),
                "text_preview": e["text"][:200] + "..."
            }
            for e in output["evidence_used"]
        ]
    }

@app.post("/edit")
def submit_edit(feedback: EditFeedback):
    """Submit operator edit to extract patterns and improve future drafts."""
    if not feedback.original_draft or not feedback.edited_draft:
        raise HTTPException(status_code=400, detail="Both original and edited drafts are required.")

    result = learner.capture_edit(
        original_draft=feedback.original_draft,
        edited_draft=feedback.edited_draft,
        context=feedback.context
    )

    return {
        "status": "learned",
        "patterns_extracted": len(result["patterns"]),
        "summary": result["summary"],
        "patterns": result["patterns"]
    }

@app.get("/patterns")
def get_patterns():
    """View all learned patterns from operator edits."""
    hints = learner.get_style_hints(max_hints=20)
    return {
        "total_edit_sessions": len(learner.patterns),
        "style_hints": hints
    }