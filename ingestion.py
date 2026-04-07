"""
Phase 1: Layout-Aware Data Engineering
Implement an ingestion pipeline using PyMuPDF4LLM.
"""

import fitz  # PyMuPDF
import pymupdf4llm
from typing import List, Dict

class MultimodalIngestor:
    def __init__(self):
        pass

    def extract_document(self, pdf_path: str) -> str:
        """
        Extracts Document text including structured Markdown tables to preserve cell relationships.
        PyMuPDF4LLM handles this natively.
        """
        md_text = pymupdf4llm.to_markdown(pdf_path)
        return md_text
        
    def extract_image_with_context(self, pdf_path: str, context_window: int = 200) -> List[Dict]:
        """
        Extract "Context-Aware Image Summaries" by capturing surrounding text.
        """
        doc = fitz.open(pdf_path)
        images_with_context = []
        
        for page_num in range(len(doc)):
            page = doc[page_num]
            text = page.get_text()
            image_list = page.get_images(full=True)
            
            for img_index, img in enumerate(image_list):
                xref = img[0]
                base_image = doc.extract_image(xref)
                image_bytes = base_image["image"]
                
                # Context approximation: grab text from the same page up to context_window
                # For robust usage, calculate exact bbox coordinates to grab strictly surrounding text
                context = text[:context_window] 
                
                images_with_context.append({
                    "page": page_num,
                    "image_bytes": image_bytes,
                    "context": context
                })
                
        return images_with_context
