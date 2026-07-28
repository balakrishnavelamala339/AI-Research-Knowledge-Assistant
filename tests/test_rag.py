from unittest.mock import MagicMock

from src.rag.qa_chain import RAGQuestionAnswering, FALLBACK_MESSAGE

def test_answer_question_returns_fallback_when_no_hits():
    stub_store=MagicMock()
    stub_store.semantic_search.return_value=[]

    qa=RAGQuestionAnswering(stub_store)
    result=qa.answer_question("What is the meaning of life?")

    assert result["answer"] == FALLBACK_MESSAGE
    assert result["citations"]==[]