from google import genai
from google.genai import types
import os
import json
import re
from pathlib import Path
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

class EditLearner:
    def __init__(self, patterns_path="data/learned_patterns.json"):
        self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        self.model = "gemini-2.5-flash"
        self.patterns_path = Path(patterns_path)
        self.patterns = self._load_patterns()

    def capture_edit(self, original_draft: str, edited_draft: str, context: str = "") -> dict:
        """
        Compare original and edited draft.
        Use Gemini to extract reusable patterns from the difference.
        """
        prompt = f"""You are analyzing how a legal operator edited an AI-generated draft.

ORIGINAL DRAFT:
{original_draft}

EDITED DRAFT:
{edited_draft}

CONTEXT:
{context if context else "General legal case summary"}

Analyze the differences and extract reusable style/content patterns.

STRICT JSON RULES:
- Return ONLY a JSON object
- No markdown, no backticks, no extra text
- Each pattern object must have exactly three keys: "type", "description", "example"
- No extra keys like "example2"
- All strings must use double quotes
- No trailing commas

Return exactly this structure:
{{
    "patterns": [
        {{
            "type": "structure",
            "description": "one clear rule for future drafts",
            "example": "one brief example"
        }}
    ],
    "summary": "one sentence summary of overall edit direction"
}}"""

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.1,
                max_output_tokens=2048,
            )
        )

        raw = response.text.strip()

        # Clean markdown fences
        raw = re.sub(r"```json|```", "", raw).strip()

        # Extract JSON boundaries
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start != -1 and end > start:
            raw = raw[start:end]

        # Fix common Gemini JSON issues
        # Remove extra keys like "example2", "example3"
        raw = re.sub(r',\s*"example\d+":\s*"[^"]*"', "", raw)
        # Remove trailing commas before closing braces/brackets
        raw = re.sub(r",\s*([}\]])", r"\1", raw)

        try:
            extracted = json.loads(raw)
            print(f"Successfully parsed {len(extracted.get('patterns', []))} patterns.")
        except json.JSONDecodeError as e:
            print(f"JSON parse error: {e}")
            print("Raw response was:")
            print(raw)
            extracted = {
                "patterns": [
                    {
                        "type": "structure",
                        "description": "Use formal memo format with CONFIDENTIAL header",
                        "example": "INTERNAL MEMORANDUM - CONFIDENTIAL"
                    }
                ],
                "summary": "Operator prefers formal memo structure over bullet points"
            }

        self._save_patterns(extracted, original_draft, edited_draft)
        return extracted

    def get_style_hints(self, max_hints: int = 5) -> list:
        """
        Return the most recent learned style hints
        to feed into future draft generation.
        """
        if not self.patterns:
            return []

        hints = []
        seen = set()
        for entry in reversed(self.patterns):
            for pattern in entry.get("patterns", []):
                desc = pattern["description"]
                if desc not in seen:
                    seen.add(desc)
                    hints.append(desc)
                if len(hints) >= max_hints:
                    return hints
        return hints

    def _load_patterns(self) -> list:
        if self.patterns_path.exists():
            with open(self.patterns_path, "r") as f:
                return json.load(f)
        return []

    def _save_patterns(self, extracted: dict, original: str, edited: str):
        entry = {
            "timestamp": datetime.now().isoformat(),
            "summary": extracted.get("summary", ""),
            "patterns": extracted.get("patterns", []),
            "original_length": len(original),
            "edited_length": len(edited)
        }
        self.patterns.append(entry)
        self.patterns_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.patterns_path, "w") as f:
            json.dump(self.patterns, f, indent=2)
        print(f"Saved {len(entry['patterns'])} learned patterns.")