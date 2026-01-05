# Quick Start Guide

Get up and running with the RAG-Anything POC in 5 minutes!

## Prerequisites Check

### 1. Verify Ollama Installation
```bash
# Check if Ollama is installed
ollama --version

# If not installed, visit: https://ollama.ai
```

### 2. Pull Required Models
```bash
# Pull LLM model (may take a few minutes)
ollama pull llama3.2:8b

# Pull embedding model
ollama pull nomic-embed-text

# Verify both models are available
ollama list
```

You should see:
```
NAME                    ID              SIZE
llama3.2:8b            abc123...       4.9 GB
nomic-embed-text       def456...       274 MB
```

## Installation

### Step 1: Navigate to Project Directory
```bash
cd /Users/sivakumarm/AI/RAGANYTHINGPOC/rag_poc
```

### Step 2: Create Virtual Environment (Recommended)
```bash
# Create virtual environment
python3 -m venv venv

# Activate it
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

This will install:
- RAG-Anything framework (LightRAG)
- Custom parser libraries (pypdf, pdfplumber, RAPID OCR)
- Utilities (requests, python-dotenv)

## Quick Test

### 1. Add a Sample PDF
```bash
# Create a simple test PDF or copy one of yours
cp ~/Documents/sample.pdf data/
```

### 2. Ingest the PDF
```bash
python main.py ingest
```

Expected output:
```
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║           RAG-ANYTHING POC WITH CUSTOM PARSER                ║
║                                                              ║
...

============================================================
PDF INGESTION
============================================================

Found 1 PDF file(s):
  1. sample.pdf

Starting ingestion with parse method: auto
------------------------------------------------------------
...
✓ Success: sample.pdf
   Parse method: pdfplumber
   Content blocks: 5
   Has tables: True
```

### 3. Query the System
```bash
python main.py query "What is the main topic of the document?"
```

### 4. Interactive Mode
```bash
python main.py interactive
```

Try asking:
- "Summarize the document"
- "What are the key findings?"
- "List any tables or data mentioned"

## Common Commands

```bash
# Ingest all PDFs from data directory
python main.py ingest

# Force OCR for scanned PDFs
python main.py ingest --parse-method ocr

# Single query
python main.py query "Your question here"

# Query with global mode (for summaries)
python main.py query "Summarize everything" --mode global

# Interactive Q&A
python main.py interactive
```

## Verify Everything Works

### Test 1: Ollama Connection
```bash
curl http://localhost:11434/api/tags
```
Should return JSON with model list.

### Test 2: Parser Import
```bash
python -c "from parsers.custom_parser import CustomPDFParser; print('Parser OK')"
```

### Test 3: Ollama Integration
```bash
python -c "from ollama_models import get_ollama_client; client = get_ollama_client(); print('Ollama OK')"
```

### Test 4: RAG Integration
```bash
python -c "import sys; sys.path.insert(0, '..'); from rag_poc.rag_integration import CustomRAGPipeline; print('RAG OK')"
```

## Troubleshooting

### "Ollama connection refused"
```bash
# Make sure Ollama is running
ollama serve

# In another terminal, verify
curl http://localhost:11434/api/tags
```

### "Module not found"
```bash
# Make sure virtual environment is activated
source venv/bin/activate

# Reinstall dependencies
pip install -r requirements.txt
```

### "No PDF files found"
```bash
# Check data directory
ls -la data/

# Add PDFs
cp /path/to/your/file.pdf data/
```

### "Model not found"
```bash
# Pull the models again
ollama pull llama3.2:8b
ollama pull nomic-embed-text
```

## Next Steps

1. **Read the Full README**: Check `README.md` for detailed documentation
2. **Add More Documents**: Place PDFs in `data/` directory
3. **Experiment with Queries**: Try different query modes (local, global, hybrid)
4. **Check Logs**: View `logs/rag_poc.log` for detailed information
5. **Explore Storage**: Check `storage/` for parsed outputs and knowledge graphs

## Performance Notes

- **First Run**: Initial ingestion takes longer (building indexes)
- **Subsequent Queries**: Much faster due to caching
- **Large PDFs**: May take several minutes to process
- **OCR**: Slower than native text extraction but necessary for scanned PDFs

## Getting Help

If you run into issues:

1. Check logs: `tail -f logs/rag_poc.log`
2. Verify Ollama: `ollama list`
3. Test parsers: Run the test commands above
4. Review README.md for detailed troubleshooting

## Example Workflow

```bash
# 1. Activate environment
source venv/bin/activate

# 2. Add your PDFs
cp ~/Documents/research/*.pdf data/

# 3. Ingest them
python main.py ingest

# 4. Start interactive mode
python main.py interactive

# In interactive mode:
# [HYBRID] Question: What are the main topics covered?
# [HYBRID] Question: mode global
# [GLOBAL] Question: Give me an overview of all documents
# [GLOBAL] Question: quit
```

Enjoy using RAG-Anything with Ollama! 🚀
