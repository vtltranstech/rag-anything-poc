#!/usr/bin/env python
"""
RAG-Anything POC - Main Console Interface

This is the main entry point for the RAG-Anything POC with:
- Custom PDF parser (pypdf, pdfplumber, RAPID OCR)
- RAG-Anything multimodal processing and knowledge graphs
- Ollama models (llama3.2:8b and nomic-embed-text)

Usage:
    # Ingest PDFs from data directory
    python main.py ingest

    # Query the RAG system
    python main.py query "What are the main topics in the documents?"

    # Interactive Q&A mode
    python main.py interactive
"""

import os
import sys
import argparse
import asyncio
import logging
from pathlib import Path

# Set up logging
log_dir = Path("logs")
log_dir.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_dir / "rag_poc.log")
    ]
)

logger = logging.getLogger(__name__)

# Import RAG integration
from rag_integration import CustomRAGPipeline


class RAGAnythingPOC:
    """Main POC application class."""

    def __init__(
        self,
        data_dir: str = "data",
        storage_dir: str = "storage",
        ollama_url: str = "http://localhost:11434",
    ):
        """
        Initialize POC.

        Args:
            data_dir: Directory containing PDF files
            storage_dir: Directory for RAG storage
            ollama_url: Ollama API URL
        """
        self.data_dir = Path(data_dir)
        self.storage_dir = Path(storage_dir)
        self.ollama_url = ollama_url

        # Create directories
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        # Initialize RAG pipeline
        logger.info("Initializing RAG pipeline...")
        self.pipeline = CustomRAGPipeline(
            working_dir=str(self.storage_dir),
            ollama_base_url=self.ollama_url,
            llm_model="llama3.1:8b",
            embedding_model="nomic-embed-text",
            enable_image_processing=True,
            enable_table_processing=True,
            enable_equation_processing=True,
        )
        logger.info("RAG pipeline initialized successfully")

    async def ingest_pdfs(self, parse_method: str = "auto"):
        """
        Ingest all PDF files from data directory.

        Args:
            parse_method: Parsing method ("auto", "ocr", "pdfplumber", "native")
        """
        print("\n" + "=" * 60)
        print("PDF INGESTION")
        print("=" * 60)

        # Check for PDF files
        pdf_files = list(self.data_dir.glob("*.pdf"))

        if not pdf_files:
            print(f"\nNo PDF files found in {self.data_dir}")
            print(f"Please add PDF files to the data directory and try again.")
            return

        print(f"\nFound {len(pdf_files)} PDF file(s):")
        for i, pdf in enumerate(pdf_files, 1):
            print(f"  {i}. {pdf.name}")

        print(f"\nStarting ingestion with parse method: {parse_method}")
        print("-" * 60)

        # Process all PDFs
        results = await self.pipeline.process_directory(
            directory=str(self.data_dir),
            parse_method=parse_method,
            output_dir=str(self.storage_dir / "parsed_output")
        )

        # Display results
        print("\n" + "=" * 60)
        print("INGESTION RESULTS")
        print("=" * 60)

        successful = 0
        failed = 0

        for result in results:
            if "error" in result:
                print(f"\n❌ Failed: {Path(result['pdf_path']).name}")
                print(f"   Error: {result['error']}")
                failed += 1
            else:
                print(f"\n✓ Success: {Path(result['pdf_path']).name}")
                print(f"   Parse method: {result['parse_method']}")
                print(f"   Content blocks: {result['content_blocks']}")
                print(f"   Has tables: {result['has_tables']}")
                successful += 1

        print(f"\n{'=' * 60}")
        print(f"Total: {len(results)} | Successful: {successful} | Failed: {failed}")
        print(f"{'=' * 60}\n")

    async def query_rag(self, question: str, mode: str = "hybrid"):
        """
        Query the RAG system.

        Args:
            question: User question
            mode: Query mode ("local", "global", "hybrid")
        """
        print("\n" + "=" * 60)
        print("QUERY")
        print("=" * 60)
        print(f"\nQuestion: {question}")
        print(f"Mode: {mode}")
        print("\nProcessing...")
        print("-" * 60)

        try:
            answer = await self.pipeline.query(question, mode=mode)

            print("\nAnswer:")
            print("-" * 60)
            print(answer)
            print("=" * 60 + "\n")

        except Exception as e:
            print(f"\n❌ Error: {e}")
            logger.error(f"Query error: {e}", exc_info=True)

    async def interactive_mode(self):
        """
        Interactive Q&A mode.
        """
        print("\n" + "=" * 60)
        print("INTERACTIVE Q&A MODE")
        print("=" * 60)
        print("\nType your questions (or 'quit' to exit)")
        print("Commands:")
        print("  - 'quit' or 'exit': Exit interactive mode")
        print("  - 'mode <local|global|hybrid>': Change query mode")
        print("=" * 60 + "\n")

        mode = "hybrid"

        while True:
            try:
                # Get user input
                question = input(f"\n[{mode.upper()}] Question: ").strip()

                if not question:
                    continue

                # Check for commands
                if question.lower() in ["quit", "exit", "q"]:
                    print("\nExiting interactive mode...")
                    break

                if question.lower().startswith("mode "):
                    new_mode = question.split(" ", 1)[1].strip().lower()
                    if new_mode in ["local", "global", "hybrid"]:
                        mode = new_mode
                        print(f"✓ Query mode changed to: {mode}")
                    else:
                        print(f"❌ Invalid mode. Use: local, global, or hybrid")
                    continue

                # Process query
                print("\nProcessing...")
                answer = await self.pipeline.query(question, mode=mode)

                print("\nAnswer:")
                print("-" * 60)
                print(answer)
                print("-" * 60)

            except KeyboardInterrupt:
                print("\n\nExiting interactive mode...")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                logger.error(f"Interactive query error: {e}", exc_info=True)

    def close(self):
        """Clean up resources."""
        self.pipeline.close()


async def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="RAG-Anything POC - Custom Parser + Ollama Integration",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Ingest PDFs from data directory
  python main.py ingest

  # Ingest with specific parse method
  python main.py ingest --parse-method ocr

  # Query the system
  python main.py query "What are the main topics?"

  # Query with specific mode
  python main.py query "Summarize the documents" --mode global

  # Interactive mode
  python main.py interactive
        """
    )

    parser.add_argument(
        "command",
        choices=["ingest", "query", "interactive"],
        help="Command to execute"
    )

    parser.add_argument(
        "query_text",
        nargs="?",
        help="Query text (required for 'query' command)"
    )

    parser.add_argument(
        "--data-dir",
        default="data",
        help="Directory containing PDF files (default: data)"
    )

    parser.add_argument(
        "--storage-dir",
        default="storage",
        help="Directory for RAG storage (default: storage)"
    )

    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434",
        help="Ollama API URL (default: http://localhost:11434)"
    )

    parser.add_argument(
        "--parse-method",
        choices=["auto", "ocr", "pdfplumber", "native"],
        default="auto",
        help="PDF parsing method (default: auto)"
    )

    parser.add_argument(
        "--mode",
        choices=["local", "global", "hybrid"],
        default="hybrid",
        help="Query mode (default: hybrid)"
    )

    args = parser.parse_args()

    # Validate query command
    if args.command == "query" and not args.query_text:
        parser.error("'query' command requires query_text argument")

    # Initialize POC
    poc = RAGAnythingPOC(
        data_dir=args.data_dir,
        storage_dir=args.storage_dir,
        ollama_url=args.ollama_url
    )

    try:
        # Execute command
        if args.command == "ingest":
            await poc.ingest_pdfs(parse_method=args.parse_method)

        elif args.command == "query":
            await poc.query_rag(args.query_text, mode=args.mode)

        elif args.command == "interactive":
            await poc.interactive_mode()

    finally:
        poc.close()


if __name__ == "__main__":
    print("""
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║           RAG-ANYTHING POC WITH CUSTOM PARSER                ║
║                                                              ║
║  Custom Parser: pypdf + pdfplumber + RAPID OCR              ║
║  RAG Framework: RAG-Anything (multimodal + graphs)          ║
║  Models: Ollama (llama3.1:8b + nomic-embed-text)            ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
    """)

    asyncio.run(main())
