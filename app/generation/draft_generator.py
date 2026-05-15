from google import genai
from google.genai import types
import os
from dotenv import load_dotenv

load_dotenv()

class DraftGenerator:
    def __init__(self):
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.model = "gemini-2.5-flash"

    def generate_draft(self, query: str, retrieved_chunks: list, style_hints: list = None) -> dict:
        """
        Generate a grounded legal draft based on retrieved evidence.
        style_hints are learned patterns from past operator edits.
        """
        evidence_block = self._build_evidence_block(retrieved_chunks)

        style_section = ""
        if style_hints:
            style_section = "\n\nSTYLE GUIDANCE FROM PAST EDITS:\n"
            style_section += "\n".join(f"- {hint}" for hint in style_hints)

        prompt = f"""You are a legal assistant at Pearson Specter Litt drafting an internal case fact summary.

STRICT RULES:
1. Only use information from the EVIDENCE section below.
2. Do not add any facts, assumptions, or conclusions not present in the evidence.
3. If something is unclear or missing, say "Not specified in documents."
4. Structure the output clearly with sections.
5. Every key claim must be traceable to the evidence.
6. Do NOT use any markdown formatting — no **, no *, no ##, no ###. Plain text only.
7. For DATE in the header, only use a date found in the evidence. If unclear write: DATE: As per source documents.
8. Generate the COMPLETE draft without truncating.
{style_section}

EVIDENCE:
{evidence_block}

TASK:
{query}

Generate a complete structured case fact summary in plain text based strictly on the evidence above."""

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
            )
        )

        return {
            "draft": response.text,
            "query": query,
            "evidence_used": retrieved_chunks,
            "style_hints_applied": style_hints or []
        }

    def _build_evidence_block(self, chunks: list) -> str:
        """Format retrieved chunks into a clear evidence block."""
        lines = []
        for i, chunk in enumerate(chunks):
            lines.append(f"[Evidence {i+1}] (Source: {chunk['source']})")
            lines.append(chunk["text"])
            lines.append("")
        return "\n".join(lines)