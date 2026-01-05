RAG-Anything POC - Data Directory
==================================

Place your PDF files in this directory for processing.

Example:
  cp ~/Documents/myfile.pdf ./data/
  cp ~/Downloads/*.pdf ./data/

Then run:
  source venv/bin/activate
  python main.py ingest

The system will automatically detect whether PDFs are:
- Native (text-based) → Uses pdfplumber
- Scanned (image-based) → Uses RAPID OCR
