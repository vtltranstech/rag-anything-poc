"""
RAG-Anything Integration with Custom Parser and Ollama Models

This module integrates:
1. Custom PDF parser (pypdf, pdfplumber, RAPID OCR)
2. RAG-Anything multimodal processing and graph construction
3. Ollama models (llama3.2:8b and nomic-embed-text)
"""

import os
import sys
import logging
import asyncio
from pathlib import Path
from typing import Dict, List, Optional, Any
from dotenv import load_dotenv

# Add RAG-Anything to path
rag_anything_path = Path(__file__).parent.parent / "RAG-Anything"
sys.path.insert(0, str(rag_anything_path))

from lightrag import LightRAG
from lightrag.utils import EmbeddingFunc, logger

from raganything import RAGAnything, RAGAnythingConfig

# Import custom parser and Ollama integration
from parsers.custom_parser import CustomPDFParser
from ollama_models import ollama_complete_if_cache, ollama_embed

# Load environment variables
load_dotenv()


class CustomRAGPipeline:
    """
    Complete RAG pipeline with custom parser and Ollama models.

    This class:
    1. Uses CustomPDFParser for document parsing
    2. Integrates with RAG-Anything for multimodal processing and knowledge graphs
    3. Uses Ollama for LLM and embeddings
    """

    def __init__(
        self,
        working_dir: str = "./storage",
        ollama_base_url: str = "http://localhost:11434",
        llm_model: str = "llama3.1:8b",
        embedding_model: str = "nomic-embed-text",
        enable_image_processing: bool = True,
        enable_table_processing: bool = True,
        enable_equation_processing: bool = True,
    ):
        """
        Initialize the RAG pipeline.

        Args:
            working_dir: Directory for RAG storage
            ollama_base_url: Ollama API base URL
            llm_model: Ollama LLM model name
            embedding_model: Ollama embedding model name
            enable_image_processing: Enable image processing
            enable_table_processing: Enable table processing
            enable_equation_processing: Enable equation processing
        """
        self.working_dir = Path(working_dir)
        self.working_dir.mkdir(parents=True, exist_ok=True)

        self.ollama_base_url = ollama_base_url
        self.llm_model = llm_model
        self.embedding_model = embedding_model

        # Initialize custom parser
        self.parser = CustomPDFParser()
        logger.info("Custom PDF parser initialized")

        # Create RAG-Anything configuration
        self.rag_config = RAGAnythingConfig(
            working_dir=str(self.working_dir),
            parser="mineru",  # We won't use this, but required for config
            parse_method="auto",
            enable_image_processing=enable_image_processing,
            enable_table_processing=enable_table_processing,
            enable_equation_processing=enable_equation_processing,
        )

        # Get embedding dimension for nomic-embed-text (768 dimensions)
        self.embedding_dim = 768

        # Initialize RAG-Anything
        self.rag = None
        self._initialize_rag()

    def _initialize_rag(self):
        """Initialize RAG-Anything with Ollama models."""

        # Define LLM model function (needs to be async)
        async def llm_model_func(prompt, system_prompt=None, history_messages=[], **kwargs):
            return ollama_complete_if_cache(
                self.llm_model,
                prompt,
                system_prompt=system_prompt,
                history_messages=history_messages,
                **kwargs,
            )

        # Define vision model function (using same LLM for now)
        # Note: For true vision capabilities, use llava or similar
        async def vision_model_func(
            prompt,
            system_prompt=None,
            history_messages=[],
            image_data=None,
            messages=None,
            **kwargs,
        ):
            # If messages format is provided (multimodal)
            if messages:
                return ollama_complete_if_cache(
                    self.llm_model,  # Can use "llava" for vision
                    "",
                    system_prompt=None,
                    history_messages=[],
                    messages=messages,
                    **kwargs,
                )
            # Traditional single image format
            elif image_data:
                # For vision, ideally use llava model
                logger.warning(
                    "Vision processing requested but using text model. "
                    "Consider using 'llava' model for better results."
                )
                return ollama_complete_if_cache(
                    self.llm_model,
                    prompt,
                    system_prompt=system_prompt,
                    history_messages=history_messages,
                    **kwargs,
                )
            # Pure text format
            else:
                return await llm_model_func(prompt, system_prompt, history_messages, **kwargs)

        # Define embedding function (needs to be async)
        async def async_embedding_wrapper(texts):
            return ollama_embed(texts, model=self.embedding_model)

        embedding_func = EmbeddingFunc(
            embedding_dim=self.embedding_dim,
            max_token_size=8192,
            func=async_embedding_wrapper,
        )

        # Initialize RAG-Anything
        self.rag = RAGAnything(
            config=self.rag_config,
            llm_model_func=llm_model_func,
            vision_model_func=vision_model_func,
            embedding_func=embedding_func,
        )

        logger.info(f"RAG-Anything initialized with Ollama models:")
        logger.info(f"  LLM: {self.llm_model}")
        logger.info(f"  Embedding: {self.embedding_model}")
        logger.info(f"  Embedding dimension: {self.embedding_dim}")

    async def process_pdf(
        self,
        pdf_path: str,
        parse_method: str = "auto",
        output_dir: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Process a PDF document through the complete RAG pipeline.

        Args:
            pdf_path: Path to PDF file
            parse_method: Parsing method ("auto", "ocr", "pdfplumber", "native")
            output_dir: Optional output directory for parsed results

        Returns:
            Processing results
        """
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info(f"Processing PDF: {pdf_path.name}")

        # Step 1: Parse PDF with custom parser
        logger.info("Step 1: Parsing PDF with custom parser")
        parsed_result = self.parser.parse_pdf(
            pdf_path,
            output_dir=output_dir,
            parse_method=parse_method
        )

        # Step 2: Convert to RAG-Anything content format
        logger.info("Step 2: Converting to RAG-Anything format")
        content_list = self.parser.convert_to_raganything_format(parsed_result)

        # Step 3: Insert into RAG-Anything for multimodal processing
        logger.info("Step 3: Inserting into RAG-Anything pipeline")
        logger.info(f"  - Content blocks: {len(content_list)}")

        # Insert content using RAG-Anything's insert_content_list method
        await self.rag.insert_content_list(
            content_list=content_list,
            file_path=str(pdf_path)
        )

        logger.info(f"Successfully processed {pdf_path.name}")

        return {
            "pdf_path": str(pdf_path),
            "parse_method": parsed_result["method"],
            "content_blocks": len(content_list),
            "has_tables": any(item["type"] == "table" for item in content_list)
        }

    async def process_directory(
        self,
        directory: str,
        parse_method: str = "auto",
        output_dir: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Process all PDF files in a directory.

        Args:
            directory: Directory containing PDF files
            parse_method: Parsing method
            output_dir: Optional output directory

        Returns:
            List of processing results
        """
        directory = Path(directory)

        if not directory.exists():
            raise FileNotFoundError(f"Directory not found: {directory}")

        # Find all PDF files
        pdf_files = list(directory.glob("*.pdf"))

        if not pdf_files:
            logger.warning(f"No PDF files found in {directory}")
            return []

        logger.info(f"Found {len(pdf_files)} PDF files to process")

        results = []

        for pdf_file in pdf_files:
            try:
                result = await self.process_pdf(pdf_file, parse_method, output_dir)
                results.append(result)
            except Exception as e:
                logger.error(f"Error processing {pdf_file.name}: {e}")
                results.append({
                    "pdf_path": str(pdf_file),
                    "error": str(e)
                })

        return results

    async def query(
        self,
        question: str,
        mode: str = "hybrid"
    ) -> str:
        """
        Query the RAG system.

        Args:
            question: User question
            mode: Query mode ("local", "global", "hybrid")

        Returns:
            Answer string
        """
        logger.info(f"Query: {question}")

        # Ensure LightRAG is initialized (loads existing data from storage)
        await self.rag._ensure_lightrag_initialized()

        result = await self.rag.aquery(question, mode=mode)
        return result

    async def query_with_multimodal(
        self,
        question: str,
        multimodal_content: List[Dict[str, Any]],
        mode: str = "hybrid"
    ) -> str:
        """
        Query with additional multimodal content.

        Args:
            question: User question
            multimodal_content: List of multimodal content items
            mode: Query mode

        Returns:
            Answer string
        """
        logger.info(f"Multimodal Query: {question}")
        result = await self.rag.aquery_with_multimodal(
            question,
            multimodal_content=multimodal_content,
            mode=mode
        )
        return result

    def close(self):
        """Clean up resources."""
        if self.rag:
            self.rag.close()
