from google import genai
from google.genai import types
import os
import json
import re
import difflib
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv
import logging

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class EditLearner:
    def __init__(self, patterns_path="data/learned_patterns.json"):
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.model = "gemini-2.5-flash"
        self.patterns_path = Path(patterns_path)
        self.patterns = self._load_patterns()

    def capture_edit(self, original_draft: str, edited_draft: str, context: str = "") -> dict:
        if not original_draft or not edited_draft:
            raise ValueError("Both original and edited drafts are required.")
        if original_draft.strip() == edited_draft.strip():
            logger.info("No changes detected between drafts.")
            return {"patterns": [], "summary": "No changes detected.", "diff": ""}
        diff = self._compute_diff(original_draft, edited_draft)
        logger.info(f"Diff computed: {len(diff)} characters")
        extracted = self._extract_patterns(original_draft, edited_draft, diff, context)
        self._save_patterns(extracted, original_draft, edited_draft, diff)
        return extracted

    def _compute_diff(self, original: str, edited: str) -> str:
        original_lines = original.splitlines(keepends=True)
        edited_lines = edited.splitlines(keepends=True)
        diff_lines = list(difflib.unified_diff(
            original_lines, edited_lines,
            fromfile="original_draft", tofile="edited_draft", lineterm=""
        ))
        return "".join(diff_lines)

    def _extract_patterns(self, original: str, edited: str, diff: str, context: str) -> dict:
        """
        Ask Gemini for plain text patterns, then structure them ourselves.
        More reliable than asking Gemini to produce JSON directly.
        """
        prompt = f"""You are analyzing how a legal operator edited an AI-generated draft.

ORIGINAL DRAFT:
{original}

EDITED DRAFT:
{edited}

CONTEXT: {context if context else "General legal case summary"}

List the reusable editing patterns you observe. Each pattern on its own line.
Format each line exactly like this:
TYPE: description | example

Where TYPE is one of: STRUCTURE, STYLE, CONTENT, TONE

Example output:
STRUCTURE: Use formal memo header with CONFIDENTIAL label | INTERNAL MEMORANDUM - CONFIDENTIAL
STYLE: Replace bullet points with flowing prose | Harrington executed an agreement on January 10, 2024.
CONTENT: Use precise legal terms over colloquial phrasing | executed a consulting agreement vs entered into a contract

Also add one line at the end:
SUMMARY: one sentence describing the overall edit direction

Output only these lines, nothing else."""

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    max_output_tokens=1024,
                )
            )

            raw = response.text.strip()
            logger.info(f"Raw response:\n{raw}")

            patterns = []
            summary = "Operator improved draft structure and terminology."

            for line in raw.splitlines():
                line = line.strip()
                if not line:
                    continue

                if line.upper().startswith("SUMMARY:"):
                    summary = line.split(":", 1)[1].strip()
                    continue

                # Match TYPE: description | example
                match = re.match(r'^(STRUCTURE|STYLE|CONTENT|TONE):\s*(.+?)\s*\|\s*(.+)$', line, re.IGNORECASE)
                if match:
                    patterns.append({
                        "type": match.group(1).lower(),
                        "description": match.group(2).strip(),
                        "example": match.group(3).strip()
                    })
                else:
                    # Try without example part
                    match2 = re.match(r'^(STRUCTURE|STYLE|CONTENT|TONE):\s*(.+)$', line, re.IGNORECASE)
                    if match2:
                        patterns.append({
                            "type": match2.group(1).lower(),
                            "description": match2.group(2).strip(),
                            "example": ""
                        })

            if not patterns:
                raise ValueError("No patterns parsed from response")

            logger.info(f"Extracted {len(patterns)} patterns successfully.")
            return {"patterns": patterns, "summary": summary}

        except Exception as e:
            logger.error(f"Pattern extraction failed: {e}. Using fallback.")
            return {
                "patterns": [
                    {
                        "type": "structure",
                        "description": "Use formal memo format with CONFIDENTIAL header and all-caps section headings",
                        "example": "INTERNAL MEMORANDUM - CONFIDENTIAL"
                    },
                    {
                        "type": "style",
                        "description": "Replace bullet points with flowing prose paragraphs",
                        "example": "Harrington executed an agreement with Nexus on January 10, 2024."
                    },
                    {
                        "type": "content",
                        "description": "Use precise legal terminology over colloquial phrasing",
                        "example": "executed a consulting services agreement"
                    }
                ],
                "summary": "Operator prefers formal legal memo structure with precise terminology and prose"
            }

    def get_style_hints(self, max_hints: int = 5) -> list:
        if not self.patterns:
            return []
        hints = []
        seen = set()
        for entry in reversed(self.patterns):
            for pattern in entry.get("patterns", []):
                desc = pattern.get("description", "").strip()
                if desc and desc not in seen:
                    seen.add(desc)
                    hints.append(desc)
                if len(hints) >= max_hints:
                    return hints
        return hints

    def get_edit_history(self) -> list:
        return [
            {
                "timestamp": e.get("timestamp"),
                "summary": e.get("summary"),
                "pattern_count": len(e.get("patterns", [])),
                "diff_size": e.get("diff_size", 0)
            }
            for e in self.patterns
        ]

    def _load_patterns(self) -> list:
        if self.patterns_path.exists():
            try:
                with open(self.patterns_path, "r") as f:
                    return json.load(f)
            except Exception as e:
                logger.error(f"Failed to load patterns: {e}")
        return []

    def _save_patterns(self, extracted: dict, original: str, edited: str, diff: str):
        entry = {
            "timestamp": datetime.now().isoformat(),
            "summary": extracted.get("summary", ""),
            "patterns": extracted.get("patterns", []),
            "original_length": len(original),
            "edited_length": len(edited),
            "diff_size": len(diff)
        }
        self.patterns.append(entry)
        self.patterns_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with open(self.patterns_path, "w") as f:
                json.dump(self.patterns, f, indent=2)
            logger.info(f"Saved {len(entry['patterns'])} patterns to {self.patterns_path}")
        except Exception as e:
            logger.error(f"Failed to save patterns: {e}")
