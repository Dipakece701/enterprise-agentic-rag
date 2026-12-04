# Ingestion & Layout-Aware Chunking (`docintel.ingestion`)

## What It Does
- Parses incoming enterprise documents (`DocumentInput`) along Markdown/section heading boundaries (`#`, `##`, `###`, `####`).
- Splits long sections into overlapping character windows (`chunk_size_chars=450`, `chunk_overlap_chars=80`).
- Prepends the parent `section_title` to each chunk and tags it with `tenant_id`, `doc_id`, and `chunk_id`.

## Why It Is Used
- Naive fixed-size chunking breaks paragraphs mid-sentence and detaches headings from their content, hurting retrieval accuracy.
- Heading-aware chunking preserves semantic context, and tenant/document metadata enables strict multi-tenant filtering and traceable `[chunk_id]` citations.
