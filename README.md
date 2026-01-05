# RAG-Anything POC with Custom Parser

A proof-of-concept implementation using RAG-Anything framework with custom PDF parsing and Ollama models.

## Features

- **Custom PDF Parser**: Smart detection between native and scanned PDFs
  - Uses `pdfplumber` for native PDFs with table extraction
  - Uses `RAPID OCR` for scanned documents
  - Automatic method selection based on text density

- **RAG-Anything Integration**: Full multimodal processing pipeline
  - Text, images, tables, and equations processing
  - Knowledge graph construction with entities and relationships
  - Multimodal context extraction

- **Ollama Models**: 100% local LLM deployment
  - LLM: `llama3.1:8b`
  - Embeddings: `nomic-embed-text` (768 dimensions)
  - No OpenAI API required

## Architecture

```
┌─────────────────┐
│  PDF Documents  │
└────────┬────────┘
         │
         ▼
┌─────────────────────────────────┐
│   Custom PDF Parser             │
│  - pypdf (fast extraction)      │
│  - pdfplumber (tables)          │
│  - RAPID OCR (scanned docs)     │
└────────┬────────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│   RAG-Anything Pipeline         │
│  - Multimodal processing        │
│  - Knowledge graph creation     │
│  - Entity/relationship extract  │
└────────┬────────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│   Ollama Models                 │
│  - LLM: llama3.1:8b            │
│  - Embeddings: nomic-embed-text │
└────────┬────────────────────────┘
         │
         ▼
┌─────────────────────────────────┐
│   Vector DB + Knowledge Graph   │
│  - nano-vectordb                │
│  - NetworkX graph               │
└─────────────────────────────────┘
```

## Prerequisites

1. **Ollama** installed and running
   ```bash
   # Install Ollama from https://ollama.ai
   
   # Pull required models
   ollama pull llama3.1:8b
   ollama pull nomic-embed-text
   ```

2. **Python 3.12+** with uv or pip

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd rag_poc
   ```

2. Create virtual environment and install dependencies:
   ```bash
   # Using uv (recommended)
   uv venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   uv pip install -r requirements.txt
   
   # Or using pip
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. Clone RAG-Anything (required dependency):
   ```bash
   cd ..
   git clone https://github.com/HKUDS/RAG-Anything.git
   cd rag_poc
   ```

## Usage

### 1. Prepare Your Documents

Place PDF files in the `data/` directory:
```bash
cp your-document.pdf data/
```

### 2. Ingest Documents

Process PDFs and build the knowledge graph:
```bash
python main.py ingest
```

Options:
- `--parse-method auto` (default): Auto-detect native vs scanned
- `--parse-method pdfplumber`: Force native PDF extraction
- `--parse-method ocr`: Force OCR for scanned PDFs

### 3. Query the System

Ask questions about your documents:
```bash
# Single query
python main.py query "What is the project about?"

# Interactive mode
python main.py interactive

# Specify query mode
python main.py query "Who are the parties?" --mode hybrid
```

Query modes:
- `local`: Entity-focused retrieval
- `global`: Relationship-focused retrieval
- `hybrid`: Combined approach (default, recommended)

## Project Structure

```
rag_poc/
├── main.py                 # Main CLI interface
├── rag_integration.py      # RAG-Anything integration
├── ollama_models.py        # Ollama API wrapper
├── parsers/
│   └── custom_parser.py    # Custom PDF parser
├── data/                   # Place PDFs here
├── storage/               # Generated RAG data
├── logs/                  # Application logs
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Configuration

Edit `rag_integration.py` to customize:
- Working directory
- Ollama base URL
- Model names
- Embedding dimensions
- Multimodal processing options

## Example Output

### Ingestion
```
============================================================
PDF INGESTION
============================================================

Found 1 PDF file(s):
  1. document.pdf

Starting ingestion with parse method: auto
------------------------------------------------------------
✓ Success: document.pdf
   Parse method: pdfplumber
   Content blocks: 1
   Has tables: False
============================================================
Total: 1 | Successful: 1 | Failed: 0
============================================================
```

### Query
```
============================================================
QUERY
============================================================

Question: What is the project about?
Mode: hybrid

Processing...
------------------------------------------------------------
Answer:
[Your answer here based on the document content]
============================================================
```

## Technical Details

### Custom Parser

The custom parser intelligently detects PDF types:
- **Native PDFs**: < 100 chars/page → Uses pdfplumber
- **Scanned PDFs**: ≥ 100 chars/page → Uses RAPID OCR
- **Table Extraction**: Automatic with pdfplumber
- **Output Format**: Compatible with RAG-Anything

### Knowledge Graph

- **Entities**: Organizations, people, locations, concepts, methods, etc.
- **Relationships**: Extracted using LLM analysis
- **Storage**: NetworkX graph + vector embeddings
- **Search**: Hybrid retrieval combining vector similarity and graph traversal

### Vector Database

- **Storage**: nano-vectordb (JSON-based)
- **Embeddings**: 768-dimensional vectors from nomic-embed-text
- **Similarity**: Cosine similarity for retrieval
- **Indexing**: Separate indices for chunks, entities, and relationships

## Troubleshooting

### Ollama Connection Error
```bash
# Check if Ollama is running
ollama list

# Restart Ollama service if needed
```

### Long Text Embedding Errors
The system automatically truncates texts > 8000 chars and uses zero vectors as fallback for failed embeddings.

### Poor Query Results
- Ensure documents are properly ingested
- Try different query modes (`local`, `global`, `hybrid`)
- Check if embeddings were generated successfully in logs

## Dependencies

Key packages:
- `lightrag-hku`: RAG framework
- `pypdf`: Fast PDF text extraction
- `pdfplumber`: Enhanced PDF parsing with tables
- `rapidocr-onnxruntime`: OCR for scanned documents
- `requests`: Ollama API communication
- `numpy`: Numerical operations

See `requirements.txt` for complete list.

## License

MIT License - See LICENSE file for details

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## Acknowledgments

- [RAG-Anything](https://github.com/HKUDS/RAG-Anything) - Multimodal RAG framework
- [Ollama](https://ollama.ai) - Local LLM deployment
- [LightRAG](https://github.com/HKUDS/LightRAG) - Underlying RAG engine

## Support

For issues and questions:
1. Check the troubleshooting section
2. Review logs in `logs/rag_poc.log`
3. Open an issue on GitHub
