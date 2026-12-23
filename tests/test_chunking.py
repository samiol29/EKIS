import pytest

from services.retrieval.chunking import chunk_document, is_heading
from services.retrieval.documents import load_documents
from services.retrieval.embeddings import Embedder
from services.retrieval.index import IndexMismatchError
from services.retrieval.pipeline import SearchService
from services.retrieval.rerank import Reranker
from tests.conftest import ROOT, make_settings

MODES = ["semantic", "fixed"]


@pytest.fixture(scope="module")
def embedder():
    return Embedder(make_settings(ROOT, records=None).embedding_model)


@pytest.fixture(scope="module")
def stored():
    return load_documents(ROOT / "storage" / "documents.json")


AWKWARD = [
    {"id": "one-huge-sentence", "text": "and the model continues " * 900},
    {"id": "no-spaces", "text": "antidisestablishmentarianism" * 400},
    {"id": "table", "text": "\n".join(f"{i} | 0.{i}{i} | {i * 7919} | n/a" for i in range(400))},
    {"id": "symbols", "text": "∑∏√∞≈≠≤≥ " * 800},
    {"id": "long-title", "text": "Short body. " * 300, "metadata": {"filename": "a_very_long_name_" * 40 + ".pdf"}},
]


def assert_whole(record, chunks, settings, embedder):
    text = record["text"]
    covered = bytearray(len(text))
    for c in chunks:
        assert c.text == text[c.start:c.end]
        ids = embedder.tokenizer(c.embed_text, truncation=False, verbose=False)["input_ids"]
        assert len(ids) <= settings.chunk_max_tokens <= embedder.max_seq_length, c.chunk_id
        covered[c.start:c.end] = b"\x01" * (c.end - c.start)
    lost = [i for i, ch in enumerate(text) if not ch.isspace() and not covered[i]]
    assert not lost, f"{record['id']}: {len(lost)} characters are in no chunk"
    assert [c.position for c in chunks] == list(range(len(chunks)))
    assert len({c.chunk_id for c in chunks}) == len(chunks)


@pytest.mark.parametrize("mode", MODES)
def test_no_stored_document_is_truncated_or_lost(tmp_path, stored, embedder, mode):
    settings = make_settings(tmp_path, chunker=mode)
    assert stored, "storage/documents.json is missing"
    for record in stored:
        assert_whole(record, chunk_document(record, settings, embedder), settings, embedder)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("record", AWKWARD, ids=lambda r: r["id"])
@pytest.mark.parametrize("size", [64, 384])
def test_awkward_input_is_never_truncated(tmp_path, embedder, mode, record, size):
    settings = make_settings(tmp_path, chunker=mode, chunk_max_tokens=size, chunk_overlap_tokens=16, chunk_min_tokens=16)
    assert_whole(record, chunk_document(record, settings, embedder), settings, embedder)


@pytest.mark.parametrize("mode", MODES)
def test_long_documents_overlap_a_little(tmp_path, embedder, mode):
    record = {"id": "d", "text": " ".join(f"Sentence number {i} describes item {i}." for i in range(300))}
    settings = make_settings(tmp_path, chunker=mode)
    chunks = chunk_document(record, settings, embedder)
    overlaps = [a.end - b.start for a, b in zip(chunks, chunks[1:])]
    assert len(chunks) > 3 and any(o > 0 for o in overlaps)
    for a, b in zip(chunks, chunks[1:]):
        if a.end > b.start:
            assert embedder.count_tokens(record["text"][b.start:a.end]) - 2 <= settings.chunk_overlap_tokens


def test_short_document_is_one_chunk(tmp_path, embedder):
    record = {"id": "d", "text": "A short note.\nIt has two lines."}
    assert [c.text for c in chunk_document(record, make_settings(tmp_path), embedder)] == [record["text"]]


def test_a_heading_starts_a_new_chunk(tmp_path, embedder):
    body = "The committee reviewed the plan and recorded its findings in the minutes. " * 8
    record = {"id": "d", "text": f"1 Background\n{body}\n2 Recommendations\n{body}"}
    chunks = chunk_document(record, make_settings(tmp_path, chunk_min_tokens=40), embedder)
    assert any(c.text.startswith("2 Recommendations") and c.section == "2 Recommendations" for c in chunks)
    assert is_heading("2 Recommendations") and not is_heading("We recommend the following.")


def test_semantic_mode_cuts_at_a_change_of_topic(tmp_path, embedder):
    cooking = ["Simmer the tomato sauce with garlic and basil.", "Drain the pasta and toss it with olive oil.",
               "Grate parmesan cheese over the warm dish.", "Season the sauce with salt and black pepper.",
               "Serve the spaghetti with fresh bread."]
    space = ["The telescope observed a distant spiral galaxy.", "Astronomers measured the redshift of the quasar.",
             "The probe entered orbit around Jupiter.", "Black holes bend light from stars behind them.",
             "The rover sampled rocks on Mars."]
    record = {"id": "d", "text": " ".join(cooking + space)}
    settings = make_settings(tmp_path, chunk_min_tokens=30, chunk_overlap_tokens=0)
    chunks = chunk_document(record, settings, embedder)
    assert any(c.text.startswith(space[0]) for c in chunks), [c.text for c in chunks]


def test_a_setting_above_the_model_limit_is_rejected(tmp_path, embedder):
    with pytest.raises(ValueError, match="exceeds the model limit"):
        chunk_document({"id": "d", "text": "x"}, make_settings(tmp_path, chunk_max_tokens=500), embedder)


def test_changing_the_chunker_needs_a_rebuild(tmp_path):
    SearchService(make_settings(tmp_path)).rebuild()
    with pytest.raises(IndexMismatchError, match="chunker"):
        SearchService(make_settings(tmp_path, chunker="fixed")).load()


def test_at_most_n_chunks_per_document(tmp_path):
    long = {"id": "long", "text": "The waterfall model has sequential phases. " * 400}
    built = SearchService(make_settings(tmp_path, [long], max_chunks_per_doc=2))
    built.rebuild()
    assert len(built._index.chunks) > 2
    assert len(built.search("waterfall", top_k=10)) == 2


def test_reranker_never_cuts_a_chunk(tmp_path, stored, embedder):
    settings = make_settings(tmp_path)
    reranker = Reranker(settings.reranker_model)
    passages = [c.embed_text for r in stored for c in chunk_document(r, settings, embedder)]
    for query in ("what is the waterfall model", "why does attention matter " * 100):
        fitted = reranker.fit_query(query, passages)
        longest = max(len(reranker.tokenizer(fitted, p, truncation=False, verbose=False)["input_ids"]) for p in passages)
        assert longest <= reranker.limit
