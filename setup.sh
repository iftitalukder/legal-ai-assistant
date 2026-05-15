#!/bin/bash
echo "Setting up Legal AI Assistant..."

# Install system dependencies
sudo apt update
sudo apt install tesseract-ocr libtesseract-dev -y

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install Python packages
pip install -r requirements.txt

echo ""
echo "================================================"
echo "Setup complete. Before running, create a .env file:"
echo "================================================"
echo ""
echo "Required:"
echo "  GEMINI_API_KEY=your_gemini_api_key"
echo ""
echo "Optional but recommended for handwritten PDFs:"
echo "  GOOGLE_APPLICATION_CREDENTIALS=/path/to/google_vision_key.json"
echo "  (Without this, EasyOCR will be used as fallback)"
echo ""
echo "Then run:"
echo "  source venv/bin/activate"
echo "  uvicorn main:app --reload"
echo ""
echo "Open: http://localhost:8000"
echo "================================================"
