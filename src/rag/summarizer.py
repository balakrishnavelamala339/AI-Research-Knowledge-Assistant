from typing import Dict,Any

import google.generativeai as genai

from config.settings import settings
from src.vector_store.manager import VectorStoreManager

MAX_CONTEXT_CHARS = 12000

genai.configure(api_key=settings.gemini_api_key)

SUMMARY_PROMPT = """Summarize the following document content in four sections:

1. Executive Summary (2-3 sentences, non-technical)
2. Technical Summary (detailed, technical audience)
3. Bullet Point Breakdown (5-8 bullets)
4. Key Takeaways (3-5 bullets)

Only use information present in the content below. Do not invent facts.

Document Content:
{content}
"""



class DocumentSummarizer:
    def __init__(self,vector_store:VectorStoreManager):
        self.vector_store = vector_store
        self.model = genai.GenerativeModel(settings.llm_model)
    
    def summarize(self, doc_id: str, file_name:str) -> Dict[str, Any]:
        hits=self.vector_store.semantic_search(query=file_name or "summary Overview",top_k =20,doc_ids=[doc_id])

        if not hits:
            return {"summary": "No indexed content found for this document."}
            
        content ="\n\n".join(h["text"] for h in hits)[:MAX_CONTEXT_CHARS]

        response = self.model.generate_content(SUMMARY_PROMPT.format(content=content))

        return {"doc_id": doc_id, "summary": response.text}