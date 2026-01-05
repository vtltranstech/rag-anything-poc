"""
Custom PDF Parser with Smart Detection

This parser intelligently selects the best parsing method based on PDF characteristics:
- Native PDFs: Uses pypdf or pdfplumber
- Scanned PDFs: Uses RAPID OCR

Integrates with RAG-Anything's multimodal processing pipeline.
"""

import os
import json
import base64
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union, Tuple, Any
from io import BytesIO

try:
    import pypdf
except ImportError:
    pypdf = None

try:
    import pdfplumber
except ImportError:
    pdfplumber = None

try:
    from rapidocr_onnxruntime import RapidOCR
except ImportError:
    RapidOCR = None

try:
    from PIL import Image
    import fitz  # PyMuPDF for converting PDF pages to images
except ImportError:
    Image = None
    fitz = None


class CustomPDFParser:
    """
    Custom PDF parser that intelligently selects parsing method based on document type.

    Compatible with RAG-Anything's parser interface.
    """

    # Logger
    logger = logging.getLogger(__name__)

    def __init__(self):
        """Initialize the custom parser and check dependencies."""
        self._check_dependencies()
        self.ocr_engine = None

    def _check_dependencies(self):
        """Check if required dependencies are installed."""
        missing_deps = []

        if pypdf is None:
            missing_deps.append("pypdf")
        if pdfplumber is None:
            missing_deps.append("pdfplumber")
        if RapidOCR is None:
            missing_deps.append("rapidocr-onnxruntime")
        if Image is None or fitz is None:
            missing_deps.append("Pillow and/or PyMuPDF")

        if missing_deps:
            raise ImportError(
                f"Missing required dependencies: {', '.join(missing_deps)}\n"
                f"Install with: pip install pypdf pdfplumber rapidocr-onnxruntime Pillow PyMuPDF"
            )

    def _initialize_ocr(self):
        """Lazy initialization of OCR engine."""
        if self.ocr_engine is None and RapidOCR is not None:
            self.ocr_engine = RapidOCR()
            self.logger.info("RAPID OCR engine initialized")

    def is_scanned_pdf(self, pdf_path: Union[str, Path]) -> bool:
        """
        Detect if a PDF is scanned (image-based) or native (text-based).

        Args:
            pdf_path: Path to the PDF file

        Returns:
            True if PDF is scanned, False if native
        """
        pdf_path = Path(pdf_path)

        try:
            # Try to extract text from first few pages
            with pdfplumber.open(pdf_path) as pdf:
                pages_to_check = min(3, len(pdf.pages))
                total_text_length = 0

                for i in range(pages_to_check):
                    page = pdf.pages[i]
                    text = page.extract_text() or ""
                    total_text_length += len(text.strip())

                # If very little text found, likely scanned
                avg_text_per_page = total_text_length / pages_to_check
                is_scanned = avg_text_per_page < 100  # Threshold: less than 100 chars per page

                self.logger.info(
                    f"PDF detection - Average text per page: {avg_text_per_page:.1f} chars, "
                    f"Classification: {'SCANNED' if is_scanned else 'NATIVE'}"
                )

                return is_scanned

        except Exception as e:
            self.logger.warning(f"Error detecting PDF type: {e}, defaulting to native parsing")
            return False

    def parse_with_pypdf(self, pdf_path: Union[str, Path]) -> str:
        """
        Parse PDF using pypdf (fast, basic text extraction).

        Args:
            pdf_path: Path to the PDF file

        Returns:
            Extracted text
        """
        pdf_path = Path(pdf_path)
        text_parts = []

        try:
            with open(pdf_path, 'rb') as file:
                pdf_reader = pypdf.PdfReader(file)

                for page_num, page in enumerate(pdf_reader.pages):
                    text = page.extract_text()
                    if text:
                        text_parts.append(f"\n--- Page {page_num + 1} ---\n")
                        text_parts.append(text)

            self.logger.info(f"pypdf extracted text from {len(pdf_reader.pages)} pages")
            return "\n".join(text_parts)

        except Exception as e:
            self.logger.error(f"pypdf parsing failed: {e}")
            raise

    def parse_with_pdfplumber(self, pdf_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Parse PDF using pdfplumber (enhanced extraction with tables).

        Args:
            pdf_path: Path to the PDF file

        Returns:
            Dictionary containing text, tables, and metadata
        """
        pdf_path = Path(pdf_path)
        result = {
            "text": [],
            "tables": [],
            "metadata": {}
        }

        try:
            with pdfplumber.open(pdf_path) as pdf:
                result["metadata"] = {
                    "pages": len(pdf.pages),
                    "metadata": pdf.metadata
                }

                for page_num, page in enumerate(pdf.pages):
                    # Extract text
                    text = page.extract_text()
                    if text:
                        result["text"].append({
                            "page": page_num + 1,
                            "content": text
                        })

                    # Extract tables
                    tables = page.extract_tables()
                    for table_idx, table in enumerate(tables):
                        if table:
                            result["tables"].append({
                                "page": page_num + 1,
                                "table_index": table_idx,
                                "data": table
                            })

                self.logger.info(
                    f"pdfplumber extracted {len(result['text'])} text blocks and "
                    f"{len(result['tables'])} tables from {len(pdf.pages)} pages"
                )

            return result

        except Exception as e:
            self.logger.error(f"pdfplumber parsing failed: {e}")
            raise

    def parse_with_ocr(self, pdf_path: Union[str, Path]) -> str:
        """
        Parse scanned PDF using RAPID OCR.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            Extracted text from OCR
        """
        pdf_path = Path(pdf_path)
        self._initialize_ocr()

        text_parts = []

        try:
            # Convert PDF pages to images using PyMuPDF
            pdf_document = fitz.open(pdf_path)

            for page_num in range(len(pdf_document)):
                page = pdf_document[page_num]

                # Render page to image (higher resolution for better OCR)
                pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))  # 2x zoom for better quality
                img_data = pix.tobytes("png")
                img = Image.open(BytesIO(img_data))

                # Perform OCR
                result, elapse = self.ocr_engine(img_data)

                if result:
                    page_text = "\n".join([line[1] for line in result if len(line) > 1])
                    text_parts.append(f"\n--- Page {page_num + 1} ---\n")
                    text_parts.append(page_text)

            pdf_document.close()

            self.logger.info(f"RAPID OCR processed {len(pdf_document)} pages")
            return "\n".join(text_parts)

        except Exception as e:
            self.logger.error(f"OCR parsing failed: {e}")
            raise

    def parse_pdf(
        self,
        pdf_path: Union[str, Path],
        output_dir: Optional[Union[str, Path]] = None,
        parse_method: str = "auto"
    ) -> Dict[str, Any]:
        """
        Main parsing method compatible with RAG-Anything interface.

        Args:
            pdf_path: Path to the PDF file
            output_dir: Output directory for results (optional)
            parse_method: Parsing method - "auto", "ocr", "native", or "pdfplumber"

        Returns:
            Dictionary containing parsed content and metadata
        """
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")

        self.logger.info(f"Parsing PDF: {pdf_path.name}")

        # Determine parsing method
        if parse_method == "auto":
            is_scanned = self.is_scanned_pdf(pdf_path)
            method = "ocr" if is_scanned else "pdfplumber"
        else:
            method = parse_method

        # Parse based on method
        if method == "ocr":
            text_content = self.parse_with_ocr(pdf_path)
            result = {
                "content": text_content,
                "method": "ocr",
                "metadata": {
                    "source": str(pdf_path),
                    "parser": "custom_rapid_ocr"
                }
            }
        elif method == "pdfplumber":
            parsed_data = self.parse_with_pdfplumber(pdf_path)
            # Combine text from all pages
            text_content = "\n\n".join([block["content"] for block in parsed_data["text"]])
            result = {
                "content": text_content,
                "tables": parsed_data["tables"],
                "method": "pdfplumber",
                "metadata": {
                    "source": str(pdf_path),
                    "parser": "custom_pdfplumber",
                    **parsed_data["metadata"]
                }
            }
        elif method == "native":
            text_content = self.parse_with_pypdf(pdf_path)
            result = {
                "content": text_content,
                "method": "pypdf",
                "metadata": {
                    "source": str(pdf_path),
                    "parser": "custom_pypdf"
                }
            }
        else:
            raise ValueError(f"Unknown parse method: {parse_method}")

        # Save to output directory if specified
        if output_dir:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            # Save as JSON
            json_path = output_dir / f"{pdf_path.stem}_parsed.json"
            with open(json_path, 'w', encoding='utf-8') as f:
                # Don't serialize the full content in JSON, just metadata
                json_result = {
                    "metadata": result.get("metadata", {}),
                    "method": result["method"],
                    "content_length": len(result["content"]),
                    "has_tables": "tables" in result and len(result["tables"]) > 0
                }
                json.dump(json_result, f, indent=2, ensure_ascii=False)

            # Save text content
            txt_path = output_dir / f"{pdf_path.stem}_content.txt"
            with open(txt_path, 'w', encoding='utf-8') as f:
                f.write(result["content"])

            self.logger.info(f"Saved parsing results to {output_dir}")

        return result

    def convert_to_raganything_format(self, parsed_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Convert parsed result to RAG-Anything's content list format.

        Args:
            parsed_result: Result from parse_pdf()

        Returns:
            List of content items in RAG-Anything format
            Format expected by RAG-Anything:
            - Text: {"type": "text", "text": "content", "page_idx": 0}
            - Table: {"type": "table", "table_body": "markdown table",
                     "table_caption": ["caption"], "page_idx": 1}
        """
        content_list = []

        # Add text content from pdfplumber (page by page)
        if "tables" in parsed_result and "text" in parsed_result:
            # pdfplumber format - has separate text blocks
            for text_block in parsed_result.get("text", []):
                content_list.append({
                    "type": "text",
                    "text": text_block["content"],
                    "page_idx": text_block["page"] - 1  # RAG-Anything uses 0-based indexing
                })

            # Add tables
            for table in parsed_result.get("tables", []):
                table_md = self._table_to_markdown(table["data"])
                content_list.append({
                    "type": "table",
                    "table_body": table_md,
                    "table_caption": [f"Table from page {table['page']}"],
                    "page_idx": table["page"] - 1  # 0-based indexing
                })
        else:
            # Simple format (pypdf or OCR) - single text content
            if "content" in parsed_result and parsed_result["content"]:
                content_list.append({
                    "type": "text",
                    "text": parsed_result["content"],
                    "page_idx": 0
                })

        return content_list

    def _table_to_markdown(self, table_data: List[List[str]]) -> str:
        """Convert table data to markdown format."""
        if not table_data:
            return ""

        lines = []

        # Header row
        if table_data:
            header = table_data[0]
            lines.append("| " + " | ".join(str(cell or "") for cell in header) + " |")
            lines.append("| " + " | ".join(["---"] * len(header)) + " |")

            # Data rows
            for row in table_data[1:]:
                lines.append("| " + " | ".join(str(cell or "") for cell in row) + " |")

        return "\n".join(lines)
