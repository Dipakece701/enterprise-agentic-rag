from docintel.ingestion.chunker import chunk_document
from docintel.retrieval.hybrid import HybridRetriever
from docintel.schemas import DocumentInput


def test_chunking_and_tenant_isolation():
    doc_a = DocumentInput(
        doc_id="doc_a",
        tenant_id="tenant_a",
        title="Security Policy",
        content="# Encryption\nUse AES-256-GCM for all PII at rest.\n\n# Access\nEnforce mTLS everywhere.",
    )
    doc_b = DocumentInput(
        doc_id="doc_b",
        tenant_id="tenant_b",
        title="Secret Roadmap",
        content="# Project Helios\nConfidential launch details for Tenant B.",
    )

    retriever = HybridRetriever()
    retriever.add_chunks(chunk_document(doc_a))
    retriever.add_chunks(chunk_document(doc_b))

    hits_a = retriever.search(tenant_id="tenant_a", query="Project Helios confidential launch", top_k_final=4)
    assert all(h.chunk.tenant_id == "tenant_a" for h in hits_a)
    assert not any(h.chunk.doc_id == "doc_b" for h in hits_a)

    hits_enc = retriever.search(tenant_id="tenant_a", query="AES-256-GCM encryption PII", top_k_final=2)
    assert len(hits_enc) >= 1
    assert hits_enc[0].chunk.doc_id == "doc_a"
