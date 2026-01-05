"""
Custom PDF Parser Module for RAG-Anything POC

This module provides custom PDF parsing capabilities using:
- pypdf for native text PDFs
- pdfplumber for enhanced text and table extraction
- RAPID OCR for scanned PDF documents
"""

from .custom_parser import CustomPDFParser

__all__ = ['CustomPDFParser']
