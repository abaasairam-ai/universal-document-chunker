#!/usr/bin/env python3
"""
universal_chunker.py — a local, structure-aware document chunker for RAG.

WHY THIS EXISTS
    Retrieval quality is decided at chunking time. If a chunk begins mid-sentence,
    or glues two unrelated clauses together, no amount of clever embedding or
    prompting will rescue the answer. This splits documents the way a human would:
    at real structural boundaries, falling back to size only when there is no
    structure left to use.

PRIVACY
    Pure local text processing. No network calls, no API keys, no telemetry.
    Safe to point at confidential material — the documents never leave the machine.

USAGE
    python universal_chunker.py <file-or-folder> [-o out.jsonl] [--max-words 400]
                                [--overlap 40] [--quiet]

    python universal_chunker.py ./contracts -o chunks.jsonl
    python universal_chunker.py report.pdf --max-words 300 --overlap 50

SUPPORTED INPUTS
    .txt  .md  .pdf  .docx        (scanned PDFs are detected and reported,
                                   not silently turned into garbage)

OUTPUT
    JSONL — one chunk per line, human-readable, inspect before you trust it.

DEPENDENCIES
    Standard library only. PDF text uses `pdftotext` (poppler) if present,
    otherwise `pypdf` if installed. DOCX is read from its XML directly.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass, field, asdict

# --------------------------------------------------------------------------
# 1. TEXT EXTRACTION
# --------------------------------------------------------------------------

TEXT_EXT = {'.txt', '.md', '.markdown', '.rst', '.csv'}


def extract_pdf(path: str) -> tuple[str, int]:
    """Return (text, page_count). Prefers poppler's pdftotext, falls back to pypdf."""
    pages = 0
    if shutil.which('pdftotext'):
        try:
            info = subprocess.run(['pdfinfo', path], capture_output=True, text=True)
            m = re.search(r'^Pages:\s+(\d+)', info.stdout, re.M)
            pages = int(m.group(1)) if m else 0
        except Exception:
            pass
        out = subprocess.run(['pdftotext', path, '-'],
                             capture_output=True, text=True, errors='replace')
        if out.returncode == 0:
            return out.stdout, pages
    try:
        from pypdf import PdfReader
        r = PdfReader(path)
        return '\n'.join((p.extract_text() or '') for p in r.pages), len(r.pages)
    except Exception as e:
        raise RuntimeError(
            f"Cannot read PDF '{os.path.basename(path)}'. Install poppler-utils "
            f"(pdftotext) or `pip install pypdf`. [{e}]")


def extract_docx(path: str) -> tuple[str, int]:
    """Pull paragraph text straight out of the .docx XML (no dependencies)."""
    with zipfile.ZipFile(path) as z:
        xml = z.read('word/document.xml').decode('utf-8', 'replace')
    xml = re.sub(r'</w:p>', '\n', xml)
    xml = re.sub(r'<w:tab[^>]*/>', '\t', xml)
    xml = re.sub(r'<[^>]+>', '', xml)
    text = re.sub(r'\n{3,}', '\n\n', xml)
    return text, 0


def extract(path: str) -> tuple[str, int]:
    ext = os.path.splitext(path)[1].lower()
    if ext in TEXT_EXT:
        return open(path, encoding='utf-8', errors='replace').read(), 0
    if ext == '.pdf':
        return extract_pdf(path)
    if ext == '.docx':
        return extract_docx(path)
    raise ValueError(f"Unsupported file type: {ext}")


def looks_scanned(text: str, pages: int) -> bool:
    """A text PDF yields plenty of words per page; a scan yields almost none."""
    if pages <= 0:
        return False
    return (len(text.split()) / pages) < 20


# --------------------------------------------------------------------------
# 2. CLEANING — strip repeated page furniture
# --------------------------------------------------------------------------

def strip_repeated_lines(text: str, min_repeats: int = 4) -> tuple[str, int]:
    """Remove headers/footers that repeat on nearly every page.

    Page furniture ("Downloaded from ...", "Page 3 of 40", a company name) is
    noise that pollutes embeddings and can cut a sentence in half. A short line
    that occurs many times is almost always furniture, not content.
    """
    lines = text.split('\n')
    counts: dict[str, int] = {}
    for ln in lines:
        s = ln.strip()
        if 0 < len(s) <= 90:
            counts[s] = counts.get(s, 0) + 1
    furniture = {s for s, c in counts.items() if c >= min_repeats}
    # never drop something that looks like real content
    furniture = {s for s in furniture
                 if not re.match(r'^\(?[0-9a-zA-Z]{1,4}[.)]\s+\w', s)}
    kept = [ln for ln in lines if ln.strip() not in furniture]
    return '\n'.join(kept), len(furniture)


PAGE_NUM = re.compile(r'^\s*(page\s+)?\d{1,4}(\s*/\s*\d{1,4}|\s+of\s+\d{1,4})?\s*$', re.I)


def clean(text: str) -> tuple[str, int]:
    text = text.replace('\f', '\n')
    text, n = strip_repeated_lines(text)
    lines = [ln for ln in text.split('\n') if not PAGE_NUM.match(ln)]
    text = '\n'.join(lines)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text, n


# --------------------------------------------------------------------------
# 3. STRUCTURE DETECTION — tried in order of confidence
# --------------------------------------------------------------------------

MD_HEADING = re.compile(r'^(#{1,6})\s+(.*\S)\s*$')
NUM_SECTION = re.compile(r'^\s*(\d{1,3}(?:\.\d{1,3})*)\s*[.)]\s+(\S.*)$')
# NOTE: deliberately case-SENSITIVE and length-limited. A lowercase "section"
# mid-sentence is a cross-reference ("...as per section 515(3)(b), specifying
# the amount..."), not a heading. Matching those shreds the document.
LEGAL_SECTION = re.compile(r'^(?:Section|Clause|Rule|Article|Schedule|Para(?:graph)?)\s+'
                           r'(\d{1,4}[A-Za-z-]*)\b\s*[.:–-]?\s*(.{0,110})$')
CAPS_HEADING = re.compile(r'^[A-Z][A-Z0-9 ,\'&()./-]{4,80}$')
UNDERLINE = re.compile(r'^[=~_-]{4,}$')


@dataclass
class Block:
    """A structural unit: a heading and the text under it."""
    heading: str | None
    level: int
    lines: list[str] = field(default_factory=list)


def _blocks_from(lines: list[str], matcher) -> list[Block] | None:
    """Build blocks wherever `matcher(line)` returns (heading, level)."""
    idxs = []
    for i, ln in enumerate(lines):
        r = matcher(ln)
        if r:
            idxs.append((i, r[0], r[1]))
    if len(idxs) < 2:
        return None
    blocks = []
    if idxs[0][0] > 0:
        blocks.append(Block(None, 0, lines[:idxs[0][0]]))
    for k, (i, head, lvl) in enumerate(idxs):
        end = idxs[k + 1][0] if k + 1 < len(idxs) else len(lines)
        blocks.append(Block(head, lvl, lines[i:end]))
    return blocks


def score_structure(blocks: list[Block]) -> float:
    """How believable is this structure? Higher is better.

    Two failure modes to catch:
      * OVER-matching  -- "Section 26(2)" as a heading forty times means the
        matcher is picking up cross-references inside sentences. Genuine
        headings are mostly unique.
      * UNDER-matching -- 6 headings across a 422-page document is not
        structure; everything then falls through to blunt size-splitting.
        So blocks should be a sensible size, neither huge nor shredded.
    """
    heads = [b.heading for b in blocks if b.heading]
    if len(heads) < 2:
        return 0.0
    uniqueness = len(set(heads)) / len(heads)

    sizes = sorted(_wc(b.lines) for b in blocks)
    median = sizes[len(sizes) // 2]
    if median < 25:                 # shredded into fragments
        fit = median / 25
    elif median <= 1200:            # a sensible section-sized block
        fit = 1.0
    else:                           # structure too sparse to be useful
        fit = max(0.1, 1200 / median)
    return uniqueness * fit


def detect_structure(text: str) -> tuple[list[Block], str]:
    """Try every strategy, keep the most believable one."""
    lines = text.split('\n')
    candidates: list[tuple[float, list[Block], str]] = []

    # a) Markdown headings — unambiguous when present
    def md(ln):
        m = MD_HEADING.match(ln)
        return (m.group(2), len(m.group(1))) if m else None
    b = _blocks_from(lines, md)
    if b:
        return b, 'markdown-headings'    # unambiguous — trust it outright

    # b) Explicit legal headings: "Section 12 — Title" at the start of a line
    def legal(ln):
        m = LEGAL_SECTION.match(ln.strip())
        if not m:
            return None
        tail = m.group(2).strip()
        # a heading does not trail off mid-clause
        if tail.endswith((',', ';', 'and', 'or', 'of', 'the', 'in')):
            return None
        return (m.group(0).strip()[:120], 1)
    b = _blocks_from(lines, legal)
    if b and len(b) >= 3:
        candidates.append((score_structure(b), b, 'legal-headings'))

    # c) Numbered sections: "1. Title" / "2.3 Title"
    def num(ln):
        m = NUM_SECTION.match(ln)
        if not m:
            return None
        # a numbered line that runs on for ages is prose, not a heading
        return ((m.group(1) + '. ' + m.group(2))[:120], m.group(1).count('.') + 1) \
            if len(m.group(2)) < 150 else None
    b = _blocks_from(lines, num)
    if b and len(b) >= 3:
        candidates.append((score_structure(b), b, 'numbered-sections'))

    # d) ALL-CAPS or underlined headings
    def caps(ln):
        s = ln.strip()
        return (s, 1) if CAPS_HEADING.match(s) else None
    b = _blocks_from(lines, caps)
    if b and len(b) >= 3:
        candidates.append((score_structure(b), b, 'caps-headings'))

    # Pick the most believable structure, if any is good enough.
    if candidates:
        score, blocks, name = max(candidates, key=lambda c: c[0])
        if score >= 0.5:
            return blocks, name

    # e) No structure worth trusting: one block; fall back to paragraphs/size
    return [Block(None, 0, lines)], 'none-plain-prose'


# --------------------------------------------------------------------------
# 4. CHUNKING
# --------------------------------------------------------------------------

SENT_END = re.compile(r'(?<=[.!?;:])\s+')


def _wc(x) -> int:
    return len(' '.join(x).split()) if isinstance(x, list) else len(x.split())


def split_paragraphs(lines: list[str]) -> list[list[str]]:
    """Group lines into paragraphs on blank lines."""
    paras, cur = [], []
    for ln in lines:
        if ln.strip():
            cur.append(ln)
        elif cur:
            paras.append(cur); cur = []
    if cur:
        paras.append(cur)
    return paras or [lines]


def split_sentences(block_text: str, max_words: int) -> list[str]:
    """Last resort — pack whole sentences up to the limit. Never cuts mid-sentence."""
    out, cur, n = [], [], 0
    for sent in SENT_END.split(block_text):
        w = len(sent.split())
        if cur and n + w > max_words:
            out.append(' '.join(cur)); cur, n = [sent], w
        else:
            cur.append(sent); n += w
    if cur:
        out.append(' '.join(cur))
    return out


def pack(units: list[list[str]], max_words: int) -> list[list[str]]:
    parts, cur, n = [], [], 0
    for u in units:
        w = _wc(u)
        if cur and n + w > max_words:
            parts.append(cur); cur, n = list(u), w
        else:
            cur.extend(u); n += w
    if cur:
        parts.append(cur)
    return parts


def chunk_block(block: Block, max_words: int) -> list[str]:
    """Split one structural block into chunk texts of <= max_words (best effort)."""
    body = '\n'.join(block.lines).strip()
    if not body:
        return []
    if _wc(body) <= max_words:
        return [body]
    parts = pack(split_paragraphs(block.lines), max_words)
    out = []
    for p in parts:
        t = '\n'.join(p).strip()
        if _wc(t) <= max_words:
            out.append(t)
        else:
            out.extend(split_sentences(t, max_words))
    return [o for o in out if o.strip()]


def add_overlap(chunks: list[str], overlap_words: int) -> list[str]:
    """Prepend the tail of the previous chunk. Helps prose, hurts law (use 0)."""
    if overlap_words <= 0 or len(chunks) < 2:
        return chunks
    out = [chunks[0]]
    for i in range(1, len(chunks)):
        tail = ' '.join(chunks[i - 1].split()[-overlap_words:])
        out.append(f"[...continued] {tail}\n{chunks[i]}")
    return out


# --------------------------------------------------------------------------
# 5. DRIVER
# --------------------------------------------------------------------------

def chunk_file(path: str, max_words: int, overlap: int) -> tuple[list[dict], dict]:
    raw, pages = extract(path)
    name = os.path.basename(path)

    if looks_scanned(raw, pages):
        return [], {'file': name, 'status': 'SCANNED — needs OCR before chunking',
                    'pages': pages, 'chunks': 0, 'strategy': None}

    text, furniture = clean(raw)
    blocks, strategy = detect_structure(text)

    chunks: list[dict] = []
    for b in blocks:
        pieces = chunk_block(b, max_words)
        if overlap and strategy == 'none-plain-prose':
            pieces = add_overlap(pieces, overlap)
        for j, piece in enumerate(pieces, start=1):
            header = f"[{name}]"
            if b.heading:
                header += f" {b.heading}"
            if len(pieces) > 1:
                header += f" (part {j} of {len(pieces)})"
            body = f"{header}\n{piece}"
            chunks.append({
                'id': f"{os.path.splitext(name)[0]}-{len(chunks)+1:05d}",
                'file': name,
                'heading': b.heading,
                'level': b.level,
                'part': j,
                'of_parts': len(pieces),
                'words': len(body.split()),
                'text': body,
            })

    sizes = sorted(c['words'] for c in chunks) or [0]
    report = {
        'file': name, 'status': 'ok', 'pages': pages, 'strategy': strategy,
        'furniture_lines_removed': furniture, 'chunks': len(chunks),
        'min_words': sizes[0], 'median_words': sizes[len(sizes) // 2],
        'max_words': sizes[-1],
        'oversize_chunks': sum(1 for s in sizes if s > max_words * 1.5),
        'continuation_chunks': sum(1 for c in chunks if c['part'] > 1),
    }
    return chunks, report


def gather(target: str) -> list[str]:
    if os.path.isfile(target):
        return [target]
    exts = TEXT_EXT | {'.pdf', '.docx'}
    found = []
    for root, _, files in os.walk(target):
        for f in sorted(files):
            if os.path.splitext(f)[1].lower() in exts:
                found.append(os.path.join(root, f))
    return found


def main() -> int:
    ap = argparse.ArgumentParser(
        description='Local structure-aware document chunker for RAG.')
    ap.add_argument('target', help='file or folder')
    ap.add_argument('-o', '--out', default='chunks.jsonl')
    ap.add_argument('--max-words', type=int, default=400)
    ap.add_argument('--overlap', type=int, default=0,
                    help='overlap words; applied only to unstructured prose')
    ap.add_argument('--quiet', action='store_true')
    a = ap.parse_args()

    files = gather(a.target)
    if not files:
        print(f"No supported documents found in {a.target}")
        return 1

    all_chunks, reports = [], []
    for p in files:
        try:
            c, r = chunk_file(p, a.max_words, a.overlap)
        except Exception as e:
            reports.append({'file': os.path.basename(p), 'status': f'ERROR: {e}',
                            'chunks': 0, 'strategy': None})
            continue
        all_chunks.extend(c); reports.append(r)

    with open(a.out, 'w', encoding='utf-8') as f:
        for c in all_chunks:
            f.write(json.dumps(c, ensure_ascii=False) + '\n')

    if not a.quiet:
        print(f"\n{'FILE':<34} {'STRATEGY':<20} {'CHUNKS':>7} {'MED':>5} {'MAX':>6}")
        print('-' * 76)
        for r in reports:
            if r['status'] != 'ok':
                print(f"{r['file'][:33]:<34} {r['status'][:40]}")
            else:
                print(f"{r['file'][:33]:<34} {r['strategy']:<20} "
                      f"{r['chunks']:>7} {r['median_words']:>5} {r['max_words']:>6}")
        print('-' * 76)
        print(f"{len(all_chunks)} chunks from {len(files)} file(s) -> {a.out}")
        odd = [r for r in reports if r['status'] == 'ok' and r['oversize_chunks']]
        if odd:
            print("\nWorth a look — chunks well over the limit (no structure to split on):")
            for r in odd:
                print(f"  {r['file']}: {r['oversize_chunks']} oversize")
        scanned = [r for r in reports if 'SCANNED' in str(r['status'])]
        if scanned:
            print("\nNeed OCR first:")
            for r in scanned:
                print(f"  {r['file']}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
