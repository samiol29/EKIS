"""
Split documents into chunks that the embedding model can read whole.

Every chunk is a contiguous slice of the stored text. Sizes are measured with the
model's own tokenizer on the exact string that is embedded: title, newline, slice.

  semantic: headings, then paragraphs, then sentences; also cut where neighbouring
            sentences stop resembling each other.
  fixed:    token windows with overlap, ignoring structure (the baseline).
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .documents import title_of

CHUNKER_VERSION = 1  # bump when chunk boundaries can change, so old indexes are rejected
TITLE_MAX_TOKENS = 32


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    position: int
    start: int
    end: int
    text: str

    @property
    def embed_text(self) -> str:
        """The exact string that is embedded and keyword-indexed."""
        return f"{self.title}\n{self.text}"


@dataclass(frozen=True)
class Unit:
    start: int
    end: int
    section: str
    new_paragraph: bool


def settings_fingerprint(settings) -> dict:
    common = {"version": CHUNKER_VERSION, "mode": settings.chunker, "max_tokens": settings.chunk_max_tokens,
              "overlap_tokens": settings.chunk_overlap_tokens}
    if settings.chunker == "semantic":
        common |= {"min_tokens": settings.chunk_min_tokens, "breakpoint_percentile": settings.chunk_breakpoint_percentile,
                   "breakpoint_window": settings.chunk_breakpoint_window}
    return common


# --- headings and sentences -------------------------------------------------

_NUMBERED = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2})*\.?|[IVX]{1,4}\.)\s+[A-Z][A-Za-z]")
_NAMED = {"abstract", "introduction", "conclusion", "conclusions", "references", "contents", "foreword",
          "executive summary", "acknowledgements", "appendix"}
_SENTENCE_END = re.compile(r"[.!?][\"')\]]?(?=\s+[\"'(\[]?[A-Z0-9•❶])|\n(?=\s*(?:[•▪●]|- ))")
_ABBREVIATION = re.compile(r"(?:\b(?:e\.g|i\.e|et al|etc|vs|cf|Fig|Figs|Eq|No|Dr|Mr|Ms|Prof|St|approx)|\b[A-Z])\.$")


def is_heading(line: str) -> bool:
    """A guess from plain text: PDF extraction has lost the font sizes."""
    s = line.strip()
    if not 3 <= len(s) <= 80 or len(s.split()) > 10 or s[-1] in ".,;:" or "|" in s:
        return False
    if _NUMBERED.match(s) or s.lower() in _NAMED:
        return True
    return s.isupper() and sum(c.isalpha() for c in s) >= 4


def _trimmed(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def split_units(text: str) -> list[Unit]:
    """Sentences, each tagged with its section and whether it opens a paragraph."""
    lines = text.splitlines(keepends=True)
    seen = Counter(line.strip() for line in lines)
    paragraphs, section, start, offset = [], "", 0, 0
    for line in lines:
        stripped = line.strip()
        heading = is_heading(line) and seen[stripped] < 3  # repeated lines are running page headers
        if heading or not stripped:
            paragraphs.append((start, offset, section))
            start = offset
            if heading:
                section = stripped
        offset += len(line)
    paragraphs.append((start, len(text), section))

    units = []
    for p_start, p_end, p_section in paragraphs:
        cuts = [m.end() for m in _SENTENCE_END.finditer(text, p_start, p_end)
                if not _ABBREVIATION.search(text[max(p_start, m.end() - 8):m.end()])]
        first = True
        for a, b in zip([p_start, *cuts], [*cuts, p_end]):
            a, b = _trimmed(text, a, b)
            if a < b:
                units.append(Unit(a, b, p_section, first))
                first = False
    return units


# --- token-measured splitting -------------------------------------------------

class _Meter:
    def __init__(self, text: str, title: str, max_tokens: int, embedder):
        self.text, self.embedder, self.max_tokens = text, embedder, max_tokens
        self.title = self._cap(title)
        self.budget = max_tokens - embedder.count_tokens(f"{self.title}\n")
        if self.budget < 1:
            raise ValueError("chunk_max_tokens leaves no room for text after the title")

    def _cap(self, title: str) -> str:
        words = title.split()
        while words and self.embedder.count_tokens(" ".join(words)) > min(TITLE_MAX_TOKENS, self.max_tokens // 4):
            words.pop()
        return " ".join(words) if words else title[:16]

    def tokens(self, start: int, end: int) -> int:
        return self.embedder.count_tokens(f"{self.title}\n{self.text[start:end]}")

    def fits(self, start: int, end: int) -> bool:
        return self.tokens(start, end) <= self.max_tokens

    def windows(self, start: int, end: int, overlap: int = 0) -> list[tuple[int, int]]:
        """Cut a span by tokens, preferring to cut between words."""
        piece = self.text[start:end]
        offsets = self.embedder.tokenizer(piece, add_special_tokens=False, return_offsets_mapping=True,
                                          truncation=False, verbose=False)["offset_mapping"]
        if not offsets:
            return []

        def word_start(i):
            return i == 0 or piece[offsets[i][0] - 1: offsets[i][0]].isspace()

        spans, i, n = [], 0, len(offsets)
        while i < n:
            j = min(i + self.budget, n)
            if j < n:
                k = j
                while k > i + self.budget // 2 and not word_start(k):
                    k -= 1
                if word_start(k):
                    j = k
            while j > i + 1 and not self.fits(start + offsets[i][0], start + offsets[j - 1][1]):
                j -= 1
            a, b = _trimmed(self.text, start + offsets[i][0], start + offsets[j - 1][1])
            if a < b:
                spans.append((a, b))
            if j >= n:
                break
            k = max(j - overlap, i + 1)
            while k < j and not word_start(k):
                k += 1
            i = k
        return spans


def _semantic_spans(meter: _Meter, settings, embedder) -> list[tuple[int, int, str]]:
    units = []
    for u in split_units(meter.text):
        if meter.fits(u.start, u.end):
            units.append(u)
        else:  # a "sentence" longer than a chunk, usually a table
            units += [Unit(a, b, u.section, u.new_paragraph and i == 0)
                      for i, (a, b) in enumerate(meter.windows(u.start, u.end))]
    if not units:
        return []

    topic_break = [False] * len(units)
    if len(units) > 2:
        vectors = embedder.encode([meter.text[u.start:u.end] for u in units])
        # Compare the few sentences before each gap with the few after it: single
        # sentences are too noisy to show where a topic changes.
        w = settings.chunk_breakpoint_window
        similarity = []
        for i in range(1, len(units)):
            before, after = vectors[max(0, i - w):i].mean(axis=0), vectors[i:i + w].mean(axis=0)
            similarity.append(before @ after / (np.linalg.norm(before) * np.linalg.norm(after) + 1e-12))
        threshold = np.percentile(similarity, settings.chunk_breakpoint_percentile)
        topic_break[1:] = [bool(s <= threshold) for s in similarity]

    spans, current = [], []

    def emit(group):
        spans.append((group[0].start, group[-1].end, group[0].section))

    def tail(group):
        """Whole trailing sentences, up to the overlap budget."""
        kept = []
        for u in reversed(group[1:]):
            candidate = [u, *kept]
            size = embedder.count_tokens(meter.text[candidate[0].start:candidate[-1].end]) - 2
            if size > settings.chunk_overlap_tokens:
                break
            kept = candidate
        return kept

    for i, unit in enumerate(units):
        if current:
            big_enough = meter.tokens(current[0].start, current[-1].end) >= settings.chunk_min_tokens
            new_section = unit.section != current[-1].section
            overflow = not meter.fits(current[0].start, unit.end)
            if big_enough and (new_section or topic_break[i]):
                emit(current)
                current = [] if new_section else tail(current)
            elif overflow:
                # Prefer to cut where a paragraph starts.
                for k in range(len(current) - 1, 0, -1):
                    if current[k].new_paragraph and meter.tokens(current[0].start, current[k - 1].end) >= settings.chunk_min_tokens:
                        emit(current[:k])
                        current = current[k:]
                        break
                if not meter.fits(current[0].start, unit.end):
                    emit(current)
                    current = tail(current)
            while current and not meter.fits(current[0].start, unit.end):
                current = current[1:]  # drop overlap that no longer fits
        current.append(unit)
    emit(current)
    return spans


def chunk_document(record: dict, settings, embedder) -> list[Chunk]:
    text = record.get("text") or ""
    if not text.strip():
        return []
    if settings.chunk_max_tokens > embedder.max_seq_length:
        raise ValueError(f"chunk_max_tokens={settings.chunk_max_tokens} exceeds the model limit {embedder.max_seq_length}")
    meter = _Meter(text, title_of(record), settings.chunk_max_tokens, embedder)

    if settings.chunker == "fixed":
        spans = [(a, b, "") for a, b in meter.windows(0, len(text), settings.chunk_overlap_tokens)]
    else:
        spans = _semantic_spans(meter, settings, embedder)

    chunks = [Chunk(f"{record['id']}:{i}", record["id"], meter.title, section, i, a, b, text[a:b])
              for i, (a, b, section) in enumerate(spans)]
    for chunk in chunks:  # never let the model truncate silently
        size = embedder.count_tokens(chunk.embed_text)
        if size > embedder.max_seq_length:
            raise RuntimeError(f"Chunk {chunk.chunk_id} has {size} tokens; the limit is {embedder.max_seq_length}")
    return chunks
