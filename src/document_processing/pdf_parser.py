from typing import List,Dict,Any,Tuple

import fitz

class PDFParser:
    def extract_text_with_metadata(self, pdf_path: str, doc_id: str) -> Tuple[List[Dict[str,Any]],int]:
        doc = fitz.open(pdf_path)
        pages=[]

        for page_num in range(len(doc)):
            text=doc[page_num].get_text("text").strip()
            if text:
                pages.append({
                    "doc_id":doc_id,
                    "page_number":page_num+1,
                    "text":self._clean(text),
                })
        total_pages=len(doc)
        doc.close()
        return pages,total_pages

    @staticmethod
    def _clean(text:str)->str:
        text=text.replace("\x00","")
        lines =[ln.strip() for ln in text.splitlines()]
        lines =[ln for ln in lines if ln]
        return "\n".join(lines)