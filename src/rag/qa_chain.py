from typing import List,Dict,Any

import google.generativeai as genai
from config.settings import settings
from src.vector_store.manager import VectorStoreManager

FALLBACK_MESSAGE = "I cannot determine the answer from the provided documents."

PROMPT_TEMPLATE = """You are an AI Research Assistant. Answer the user's question using ONLY
the provided document context below. Do not use outside knowledge. If the context does not
contain enough information to answer, respond exactly with: "{fallback}"

Conversation History:
{history}

Context:
{context}

Question: {question}

Give a direct answer, then list the source documents and page numbers you used.
"""
genai.configure(api_key=settings.gemini_api_key)

class RAGQuestionAnswering:
    def __init__(self,vector_store:VectorStoreManager):
        self.vector_store=vector_store
        self.model = genai.GenerativeModel(settings.llm_model)

    def answer_question(self, query:str, session_history:str="",doc_ids: List[str] = None) -> Dict[str,Any]:
        hits= self.vector_store.semantic_search(query,top_k=settings.top_k, doc_ids=doc_ids)

        if not hits:
            return {
                "answer":FALLBACK_MESSAGE,
                "citations":[],
                "retrieved_context":[],
            }
        
        context_str = ""
        citations = []
        for h in hits:
            context_str += f"\n--- Source: {h['file_name']} (Page {h['page_number']}) ---\n{h['text']}\n"
            citations.append({"document": h["file_name"], "doc_id": h["doc_id"], "page": h["page_number"]})


        prompt =PROMPT_TEMPLATE.format(
            fallback=FALLBACK_MESSAGE,
            history=session_history or "(none)",
            context=context_str,
            question=query,
        )

        response = self.model.generate_content(prompt)

        return {
            "answer":response.choices[0].message.content,
            "citations":citations,
            "retrieved_context":[h["text"] for h in hits],
        }