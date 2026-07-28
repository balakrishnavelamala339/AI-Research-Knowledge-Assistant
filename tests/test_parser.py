from src.document_processing.chunker import TextChunker

def test_chunker_preserves_page_number():
    chunker=TextChunker(chunk_size=50,chunk_overlap=10)
    pages=[{"doc_id":"doc1", "page_number":1, "text":"a"*120}]
    chunks=chunker.create_chunks(pages)

    assert all(c["page_number"] == 1 for c in chunks)
    assert all(c["doc_id"] == "doc1" for c in chunks)


def test_chunker_overlap_produces_multiple_chunks():
    chunker=TextChunker(chunk_size=50,chunk_overlap=10)
    pages=[{"doc_id":"doc1", "page_number":1, "text":"x"*120}]
    chunks=chunker.create_chunks(pages)

    assert len(chunks) >1

def test_chunker_rejects_invalid_overlap():
    try:
        TextChunker(chunk_size=100,chunk_overlap=100)
        assert False, "Expected ValueError for overlap >= chunk_size"
    except ValueError:
        pass

def test_chunker_skips_empty_pages():
    chunker=TextChunker(chunk_size=50,chunk_overlap=10)
    pages=[{"doc_id":"doc1", "page_number":1, "text":""}]
    chunks=chunker.create_chunks(pages)
    assert chunks==[]

