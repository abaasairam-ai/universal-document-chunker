# Universal Document Chunker

A local, structure-aware document chunker for RAG pipelines. Splits PDFs, Word
files, Markdown and plain text into retrieval-ready chunks — at real structural
boundaries, never mid-sentence.

**Runs entirely on your machine. No network calls, no API keys, no telemetry.**
Safe to point at confidential client documents.

```bash
python universal_chunker.py ./contracts -o chunks.jsonl
python universal_chunker.py notice.pdf --max-words 300
python universal_chunker.py report.docx --overlap 40
```

---

## Why chunking decides everything

Retrieval quality is settled at chunking time, not at model time. A chunk that
starts mid-sentence, or that fuses two unrelated clauses, cannot be rescued by a
better embedding model or a cleverer prompt. The document is either cut at
meaningful boundaries or it isn't.

## What it does

| Stage | Behaviour |
|---|---|
| **Extract** | `.pdf` (poppler / pypdf) · `.docx` (reads the XML directly) · `.txt` `.md` `.csv` |
| **Detect scans** | Image-only PDFs are reported as needing OCR, not silently turned into garbage |
| **Clean** | Strips repeated page furniture — running headers, footers, page numbers |
| **Detect structure** | Markdown headings · legal headings · numbered sections · ALL-CAPS headings · plain prose |
| **Split** | At structure first; paragraphs next; whole sentences last. Never mid-sentence |
| **Label** | Every chunk carries its source file, heading and part number |
| **Report** | Per-file strategy, chunk count, size distribution, warnings |

## Structure detection is *scored*, not first-match

This is the part worth explaining, because the naive approach fails badly.

An early version took the first pattern that matched. On a 422-page tax
regulation it latched onto lines beginning "Section 515(3)(b)…" — which were
**cross-references inside sentences**, not headings — and shredded the document.

The fix was to generate every candidate structure and score it, catching two
opposite failure modes:

- **Over-matching** — the same heading recurring dozens of times means the
  matcher is catching in-sentence references. Real headings are mostly unique.
- **Under-matching** — 6 headings across 422 pages isn't structure either; the
  document then falls through to blunt size-splitting.

So the score rewards *unique* headings that produce *sensibly sized* blocks. On
the same document this moved detection from 6 useless blocks to 210 correct
ones.

## Output

JSONL, one chunk per line — deliberately readable so you can inspect before
trusting it.

```json
{"id": "notice-00007", "file": "notice.pdf", "heading": "3. Grounds of demand",
 "level": 1, "part": 2, "of_parts": 3, "words": 312, "text": "..."}
```

Each chunk's `text` opens with a provenance line — `[notice.pdf] 3. Grounds of
demand (part 2 of 3)` — so the heading is searchable and the citation is already
present when the model answers.

## Options

| Flag | Default | Notes |
|---|---|---|
| `--max-words` | 400 | Target chunk size |
| `--overlap` | 0 | Words carried between chunks. Applied **only** to unstructured prose |
| `-o` | `chunks.jsonl` | Output path |
| `--quiet` | off | Suppress the report |

**On overlap:** useful for flowing prose where an idea spans a boundary. For
structured legal text keep it at 0 — sections are self-contained, and overlap
duplicates law, which is worse than useless in a tax or compliance assistant.

## Tested on

| Document | Detected as | Result |
|---|---|---|
| Income-tax Rules, 2026 (422pp PDF) | `numbered-sections` | 665 chunks, median 310 words |
| Markdown README | `markdown-headings` | 8 chunks, all headings unique |
| Word résumé (.docx) | `caps-headings` | 6 chunks |
| Unstructured prose (.txt) | `none-plain-prose` | size-split, sentence-safe |
| Image-only PDF | — | correctly flagged "needs OCR" |

## Honest limitations

1. **A purpose-built chunker beats this on any specific document.** The
   companion Income-tax Act chunker knows about that Act's quirks — `443.9[***]`,
   `94 . (1)`, slab tables that look like section starts, footnotes that hijack
   the numbering. This one can't know those. Expect ~80% of the benefit
   generically, with the last 20% needing per-document tuning.
2. **Tables are the weak point.** `pdftotext` flattens a table into a column
   stream, so cells lose their row/column relationship. For table-heavy files use
   a layout-aware extractor (PyMuPDF, `unstructured`, Docling) first.
3. **Scanned PDFs need OCR** before this can help — it detects and tells you.
4. **`.doc` (legacy) unsupported** — convert to `.docx` first.

## Dependencies

Python standard library only. Optionally `pdftotext` (poppler-utils) or `pypdf`
for PDFs — it uses whichever is present.
