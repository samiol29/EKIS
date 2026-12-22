"""
The expected numbers below were worked out by hand from the Lucene BM25 formula,
with k1 = 1.2 and b = 0.75, before running the library:

  idf(t)   = ln(1 + (N - df + 0.5) / (df + 0.5))
  score    = sum over query terms of  idf * tf / (tf + k1 * (1 - b + b * dl / avgdl))

  A = "zebra zebra river"                     dl 3
  B = "zebra river river river river river"   dl 6
  C = "mango river"                           dl 2
  D = "copper violin river"                   dl 3
  N = 4, avgdl = 3.5, query = "zebra mango river"

  idf: zebra ln 2 = 0.69315   mango ln(10/3) = 1.20397   river ln(10/9) = 0.10536
  k1 * (1 - b + b*dl/avgdl):   dl 2: 0.81429   dl 3: 1.07143   dl 6: 1.84286

  A: 0.69315 * 2/3.07143 + 0.10536 * 1/2.07143            = 0.45136 + 0.05086 = 0.50222
  B: 0.69315 * 1/2.84286 + 0.10536 * 5/6.84286            = 0.24382 + 0.07699 = 0.32081
  C: 1.20397 * 1/1.81429 + 0.10536 * 1/1.81429            = 0.66361 + 0.05807 = 0.72168
  D:                       0.10536 * 1/2.07143            = 0.05086

A word counter scores A, B and C equally (two query words each).
"""
import math

import pytest

from services.retrieval.bm25 import BM25Index, tokenize
from services.retrieval.index import IndexMismatchError
from services.retrieval.pipeline import SearchService
from tests.conftest import make_settings

CORPUS = ["zebra zebra river", "zebra river river river river river", "mango river", "copper violin river"]
QUERY = "zebra mango river"
NAMES = "ABCD"


def formula(query, corpus, k1=1.2, b=0.75):
    docs = [d.split() for d in corpus]
    avgdl = sum(map(len, docs)) / len(docs)
    scores = []
    for d in docs:
        total = 0.0
        for term in query.split():
            df = sum(term in other for other in docs)
            tf = d.count(term)
            if tf:
                total += math.log(1 + (len(docs) - df + 0.5) / (df + 0.5)) * tf / (tf + k1 * (1 - b + b * len(d) / avgdl))
        scores.append(total)
    return scores


def search(corpus, query):
    index = BM25Index(corpus, [f"{i:03}" for i in range(len(corpus))], k1=1.2, b=0.75)
    return index.search(query, len(corpus))


def test_ranking_and_scores_match_the_hand_calculation():
    assert tokenize(CORPUS + [QUERY]) == [d.split() for d in CORPUS + [QUERY]]  # no stemming or stopwords at play
    hits = search(CORPUS, QUERY)
    assert [NAMES[row] for row, _ in hits] == ["C", "A", "B", "D"]
    assert [score for _, score in hits] == pytest.approx([0.72168, 0.50222, 0.32081, 0.05086], abs=1e-4)
    by_row = dict(hits)
    assert [by_row[i] for i in range(4)] == pytest.approx(formula(QUERY, CORPUS), abs=1e-5)


def test_a_rare_word_beats_a_common_word_repeated():
    corpus = ["system system system system", "quaternion", "system design", "system test", "system log"]
    assert search(corpus, "quaternion system")[0][0] == 1


def test_a_shorter_document_wins_when_counts_are_equal():
    corpus = ["penguin " + "filler word " * 30, "penguin colony"]
    assert search(corpus, "penguin")[0][0] == 1


def test_word_fragments_do_not_match():
    assert [row for row, _ in search(["she said it again", "ai policy"], "ai")] == [1]


def test_stopwords_alone_match_nothing():
    assert search(["the cat is on the mat", "a dog"], "the is on a") == []


def test_word_forms_are_stemmed():
    assert [row for row, _ in search(["he was running home", "a red apple"], "runs")] == [0]


def test_unknown_words_and_empty_indexes():
    assert search(["mango river"], "xylophone") == []
    assert search([], "mango") == []
    assert search(["the of"], "mango") == []


def test_keyword_and_vector_indexes_stay_in_step(tmp_path):
    service = SearchService(make_settings(tmp_path))
    service.rebuild()

    def in_step():
        status = service.status()
        assert status["chunks"] == status["vectors"] == len(service._index.bm25)

    new = service.add_document("The xylophone rehearsal moved to Friday.", {"filename": "music.txt"})
    in_step()
    assert service.search("xylophone", method="bm25")[0].doc_id == new
    assert service.remove_document(new)
    in_step()
    assert service.search("xylophone", method="bm25") == []
    reloaded = SearchService(service.settings).load()
    assert len(reloaded._index.bm25) == len(reloaded._index.chunks)


def test_bm25_results_carry_their_score(tmp_path):
    service = SearchService(make_settings(tmp_path))
    service.rebuild()
    top = service.search("data residency records", method="bm25", use_rerank=False)[0]
    assert top.doc_id == "privacy" and top.scores["bm25"] > 0 and top.scores["vector"] is None
    assert top.score == top.scores["fusion"] == pytest.approx(1 / 61)


def test_changed_bm25_settings_need_a_rebuild(tmp_path):
    SearchService(make_settings(tmp_path)).rebuild()
    with pytest.raises(IndexMismatchError, match="bm25"):
        SearchService(make_settings(tmp_path, bm25_b=0.4)).load()
