"""Tests unitaires pour src/rag_pipeline.py avec un faux client LLM (zéro réseau)."""
from __future__ import annotations

import json
from typing import Any, Dict, Iterator, List, Optional

import pytest

from src.config import BASE_DIR, DEFAULT_REFUSAL_THRESHOLD, REFUSAL_MESSAGE, masked_api_key
from src.llm_client import LLMResponse
from src.loader import load_corpus
from src.rag_pipeline import (
    Citation,
    ComparisonResult,
    LLMOnlyResponse,
    RAGPipeline,
    RAGResponse,
    format_sources_markdown,
)
from src.retriever import HybridRetriever

CORPUS_DIR = BASE_DIR / "corpus (1)"


class FakeLLMClient:
    """Faux client compatible GemmaClient sans aucun appel réseau."""

    def __init__(self, responses: Optional[List[LLMResponse]] = None, model: str = "fake/gemma-4-31B") -> None:
        self.responses: List[LLMResponse] = list(responses or [])
        self.model = model
        self.calls: List[Dict[str, Any]] = []

    def is_configured(self) -> bool:
        return True

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1024,
        json_mode: bool = False,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "json_mode": json_mode,
            }
        )
        if self.responses:
            return self.responses.pop(0)
        return LLMResponse(
            text="Réponse par défaut.",
            model=self.model,
            latency_ms=12.0,
            usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        )

    def stream_chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.1,
        max_tokens: int = 1024,
    ) -> Iterator[str]:
        yield "fake stream"

    def health_check(self) -> Dict[str, Any]:
        return {"ok": True, "model": self.model, "latency_ms": 5.0}


@pytest.fixture(scope="module")
def retriever() -> HybridRetriever:
    _, chunks = load_corpus(CORPUS_DIR)
    ret = HybridRetriever(chunks=chunks, index_dir=None, embedding_backend="auto")
    ret.build_index(force=True)
    return ret


class TestRAGPipelineRefusalAndGating:
    """Vérifie le refus pré-LLM et la détection de refus côté LLM."""

    def test_pre_llm_refusal_on_q14_never_calls_llm(self, retriever: HybridRetriever) -> None:
        fake = FakeLLMClient()
        pipeline = RAGPipeline(
            retriever=retriever,
            llm_client=fake,
            refusal_threshold=DEFAULT_REFUSAL_THRESHOLD,
            top_k=5,
        )
        resp = pipeline.answer("Quelle est la politique de l'université concernant les fusées étudiantes ?")

        assert isinstance(resp, RAGResponse)
        assert resp.status == "refused_low_score"
        assert resp.is_refusal is True
        assert resp.answer == REFUSAL_MESSAGE
        assert resp.citations == []
        assert resp.top_score < DEFAULT_REFUSAL_THRESHOLD
        assert len(fake.calls) == 0, "Le LLM ne doit pas être appelé quand le score est sous le seuil"

    def test_llm_refusal_detection(self, retriever: HybridRetriever) -> None:
        payload = json.dumps(
            {
                "status": "refused",
                "answer": REFUSAL_MESSAGE,
                "citations": [],
            },
            ensure_ascii=False,
        )
        fake = FakeLLMClient(
            responses=[LLMResponse(text=payload, model="fake/gemma-4-31B", latency_ms=25.0, usage={})]
        )
        pipeline = RAGPipeline(retriever=retriever, llm_client=fake, refusal_threshold=0.05)
        resp = pipeline.answer("Quel est le délai de dépôt d'une demande de dérogation d'inscription ?")

        assert resp.is_refusal is True
        assert resp.status == "refused_llm"
        assert len(fake.calls) == 1


class TestRAGPipelineParsingAndCitations:
    """Vérifie le parsing JSON strict (y compris markdown-fenced) et la vérification des citations."""

    def test_markdown_fenced_json_and_drops_hallucinated_doc_999(
        self, retriever: HybridRetriever
    ) -> None:
        fenced_output = (
            "```json\n"
            + json.dumps(
                {
                    "status": "answered",
                    "answer": "Non, l'inscription après le 15 septembre nécessite une dérogation jusqu'au 30 septembre.",
                    "citations": [
                        {
                            "document_id": "DOC-002",
                            "section": "Dérogation",
                            "exact_quote": "Une demande de dérogation peut être déposée jusqu'au 30 septembre",
                        },
                        {
                            "document_id": "DOC-999",
                            "section": "Article imaginaire",
                            "exact_quote": "Texte inventé par le modèle.",
                        },
                    ],
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n```"
        )
        fake = FakeLLMClient(
            responses=[LLMResponse(text=fenced_output, model="fake/gemma-4-31B", latency_ms=42.5, usage={})]
        )
        pipeline = RAGPipeline(retriever=retriever, llm_client=fake, refusal_threshold=DEFAULT_REFUSAL_THRESHOLD)
        resp = pipeline.answer("Puis-je m'inscrire après le 15 septembre ?")

        assert resp.status == "answered"
        assert resp.is_refusal is False
        assert "30 septembre" in resp.answer
        assert len(resp.citations) == 1, "La citation hallucinée DOC-999 doit être supprimée"
        cit = resp.citations[0]
        assert isinstance(cit, Citation)
        assert cit.document_id == "DOC-002"
        assert cit.verified is True
        assert cit.titre
        assert cit.fichier.endswith("02_inscriptions.md")
        assert cit.source_url.startswith("https://")
        assert cit.version

        md = format_sources_markdown(resp)
        assert "DOC-002" in md
        assert "DOC-999" not in md

    def test_llm_error_does_not_leak_api_key(self, retriever: HybridRetriever) -> None:
        fake_key = "sk-test-SUPERSECRETKEY123456789"
        masked = masked_api_key(fake_key)
        assert fake_key not in masked
        assert "SUPERSECRET" not in masked

        # Vérifie également un cas vide / court
        assert masked_api_key("") == "Non configurée"

        fake = FakeLLMClient(
            responses=[
                LLMResponse(
                    text="",
                    model="fake/gemma-4-31B",
                    latency_ms=10.0,
                    usage={},
                    error=f"HTTP 401 Unauthorized (clé {masked})",
                )
            ]
        )
        pipeline = RAGPipeline(retriever=retriever, llm_client=fake, refusal_threshold=DEFAULT_REFUSAL_THRESHOLD)
        resp = pipeline.answer("Quelle est la durée minimale d'un stage de licence ?")
        assert resp.status == "error"
        assert fake_key not in resp.answer
        assert fake_key not in (resp.notes or "")


class TestCompareStructure:
    """Vérifie la structure du comparatif LLM seul vs RAG."""

    def test_compare_returns_both_sides(self, retriever: HybridRetriever) -> None:
        rag_payload = json.dumps(
            {
                "status": "answered",
                "answer": "La durée minimale d'un stage de licence est de 12 semaines.",
                "citations": [
                    {
                        "document_id": "DOC-006",
                        "section": "Durée du stage",
                        "exact_quote": "Le stage obligatoire de licence dure 12 semaines minimum.",
                    }
                ],
            },
            ensure_ascii=False,
        )
        fake = FakeLLMClient(
            responses=[
                LLMResponse(text=rag_payload, model="fake/gemma-4-31B", latency_ms=30.0, usage={}),
                LLMResponse(
                    text="En général, un stage de licence dure 8 semaines.",
                    model="fake/gemma-4-31B",
                    latency_ms=20.0,
                    usage={},
                ),
            ]
        )
        pipeline = RAGPipeline(retriever=retriever, llm_client=fake, refusal_threshold=DEFAULT_REFUSAL_THRESHOLD)
        comp = pipeline.compare("Quelle est la durée minimale d'un stage de licence ?")

        assert isinstance(comp, ComparisonResult)
        assert isinstance(comp.rag, RAGResponse)
        assert isinstance(comp.llm_only, LLMOnlyResponse)
        assert comp.query == "Quelle est la durée minimale d'un stage de licence ?"
        assert comp.rag.status == "answered"
        assert any(c.document_id == "DOC-006" for c in comp.rag.citations)
        assert comp.llm_only.answer.strip() != ""
        assert comp.llm_only.latency_ms >= 0.0
