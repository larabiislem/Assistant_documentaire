"""Tests unitaires pour src/retriever.py (normalisation FR, recherche hybride, Q01-Q15)."""
from __future__ import annotations

from typing import Dict, List

import pytest

from src.config import BASE_DIR, DEFAULT_REFUSAL_THRESHOLD
from src.loader import TestQuestion, load_corpus, load_test_questions
from src.retriever import HybridRetriever, RetrievedChunk

CORPUS_DIR = BASE_DIR / "corpus (1)"


@pytest.fixture(scope="module")
def retriever() -> HybridRetriever:
    """Construit un retriever hybride en mémoire (sans pollution du cache)."""
    _, chunks = load_corpus(CORPUS_DIR)
    ret = HybridRetriever(chunks=chunks, index_dir=None, embedding_backend="auto")
    ret.build_index(force=True)
    return ret


@pytest.fixture(scope="module")
def questions() -> Dict[str, TestQuestion]:
    return {q.question_id: q for q in load_test_questions(CORPUS_DIR)}


def _normalize_helper(text: str) -> str:
    """Récupère la fonction de normalisation française exposée par src.retriever."""
    import src.retriever as ret_mod

    for name in ("normalize_french", "normalize_text", "_normalize_text", "preprocess_french"):
        fn = getattr(ret_mod, name, None)
        if callable(fn):
            return str(fn(text))
    pytest.skip("Aucune fonction de normalisation publique exposée dans src.retriever")


class TestFrenchNormalization:
    """Vérifie le traitement des accents, apostrophes et conservation des chiffres/mots-clés."""

    def test_accents_apostrophes_and_numbers(self) -> None:
        raw = "L'inscription à la bibliothèque le 3 octobre 2026 : 15 000 dinars, Wi-Fi & VPN !"
        norm = _normalize_helper(raw)
        low = norm.lower()
        assert "é" not in low and "è" not in low and "à" not in low
        assert "2026" in low
        assert "octobre" in low
        assert "bibliotheque" in low
        assert "inscription" in low


class TestHybridRetriever:
    """Vérifie le rappel des bons documents sur les questions de test et le seuil de refus."""

    def test_backend_info_and_output_structure(self, retriever: HybridRetriever) -> None:
        info = retriever.backend_info()
        assert isinstance(info, dict)
        assert len(info) > 0

        results = retriever.retrieve("Quelle est la durée d'un stage de licence ?", top_k=5)
        assert len(results) == 5
        assert all(isinstance(r, RetrievedChunk) for r in results)
        ranks = [r.rank for r in results]
        assert ranks == [1, 2, 3, 4, 5]
        scores = [r.combined_score for r in results]
        assert all(0.0 <= s <= 1.0 for s in scores)
        assert scores == sorted(scores, reverse=True)

    @pytest.mark.parametrize(
        "qid,expected_doc",
        [
            ("Q01", "DOC-002"),
            ("Q03", "DOC-004"),
            ("Q04", "DOC-004"),
            ("Q05", "DOC-005"),
            ("Q06", "DOC-005"),
            ("Q07", "DOC-006"),
            ("Q09", "DOC-004"),
            ("Q11", "DOC-009"),
            ("Q12", "DOC-003"),
            ("Q13", "DOC-003"),
            ("Q15", "DOC-004"),
        ],
    )
    def test_expected_document_in_top_5(
        self,
        retriever: HybridRetriever,
        questions: Dict[str, TestQuestion],
        qid: str,
        expected_doc: str,
    ) -> None:
        q = questions[qid]
        results = retriever.retrieve(q.question, top_k=5, diversify_docs=True)
        retrieved_docs: List[str] = [r.chunk.document_id for r in results]
        assert expected_doc in retrieved_docs, (
            f"{qid} ({q.question!r}): attendu {expected_doc}, obtenu {retrieved_docs}"
        )
        assert results[0].combined_score >= DEFAULT_REFUSAL_THRESHOLD, (
            f"{qid}: score top-1 ({results[0].combined_score:.3f}) sous le seuil {DEFAULT_REFUSAL_THRESHOLD}"
        )

    def test_q08_multi_doc_retrieves_both_doc010_and_doc007(
        self,
        retriever: HybridRetriever,
        questions: Dict[str, TestQuestion],
    ) -> None:
        q08 = questions["Q08"]
        results = retriever.retrieve(q08.question, top_k=5, diversify_docs=True)
        retrieved_docs = {r.chunk.document_id for r in results}
        assert "DOC-010" in retrieved_docs, (
            f"Q08: DOC-010 manquant dans le top-5 : {[r.chunk.document_id for r in results]}"
        )
        assert "DOC-007" in retrieved_docs, (
            f"Q08: DOC-007 manquant dans le top-5 : {[r.chunk.document_id for r in results]}"
        )

    def test_q14_off_topic_scores_below_refusal_threshold(
        self,
        retriever: HybridRetriever,
        questions: Dict[str, TestQuestion],
    ) -> None:
        q14 = questions["Q14"]
        results = retriever.retrieve(q14.question, top_k=5, diversify_docs=True)
        top_score = results[0].combined_score if results else 0.0
        assert top_score < DEFAULT_REFUSAL_THRESHOLD, (
            f"Q14 hors-sujet devrait scorer < {DEFAULT_REFUSAL_THRESHOLD}, obtenu {top_score:.4f} "
            f"(top chunk: {results[0].chunk.document_id} - {results[0].chunk.section})"
        )

    def test_empty_query_returns_empty_or_zero_score(self, retriever: HybridRetriever) -> None:
        results = retriever.retrieve("   ", top_k=5)
        assert results == [] or results[0].combined_score < DEFAULT_REFUSAL_THRESHOLD
