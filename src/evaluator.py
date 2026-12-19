from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set

from pydantic import BaseModel, Field

from src.config import get_settings
from src.llm_client import GemmaClient
from src.loader import TestQuestion, load_corpus, load_test_questions
from src.rag_pipeline import RAGPipeline, _looks_like_refusal
from src.retriever import HybridRetriever, normalize_french_text, tokenize_french


_NUMBER_WORD_EQUIV: Dict[str, str] = {
    "zero": "0",
    "un": "1",
    "une": "1",
    "deux": "2",
    "trois": "3",
    "quatre": "4",
    "cinq": "5",
    "six": "6",
    "sept": "7",
    "huit": "8",
    "neuf": "9",
    "dix": "10",
    "onze": "11",
    "douze": "12",
    "quinze": "15",
    "seize": "16",
    "vingt": "20",
    "trente": "30",
    "quarante": "40",
    "soixante": "60",
}

# Companion documents expected for multi-document / contradiction questions
_MULTI_DOC_COMPANIONS: Dict[str, List[str]] = {
    "Q08": ["DOC-010", "DOC-007"],
}


def _canonical_keyword_tokens(text: str) -> Set[str]:
    """Extract normalized, stemmed keyword set with French number word unification."""
    raw = tokenize_french(text, remove_stopwords=True, apply_stemming=True)
    out: Set[str] = set()
    for tok in raw:
        out.add(_NUMBER_WORD_EQUIV.get(tok, tok))
    # Also detect simple "non" / "oui" polarity explicitly
    norm = normalize_french_text(text)
    if norm.startswith("non ") or norm == "non":
        out.add("non")
    if norm.startswith("oui ") or norm == "oui":
        out.add("oui")
    return out


def compute_keyword_score(expected: str, actual: str) -> float:
    """Compute recall of expected content keywords in actual answer [0.0, 1.0]."""
    if not expected or not actual:
        return 0.0
    exp_tokens = _canonical_keyword_tokens(expected)
    if not exp_tokens:
        return 1.0
    act_tokens = _canonical_keyword_tokens(actual)

    # Also match raw substring for numbers/months/exact stems
    norm_actual = normalize_french_text(actual)
    hits = 0
    for tok in exp_tokens:
        if tok in act_tokens or (len(tok) >= 4 and tok in norm_actual):
            hits += 1
    return round(hits / len(exp_tokens), 4)


def _llm_only_looks_refused(text: str) -> bool:
    if not text:
        return False
    if _looks_like_refusal(text):
        return True
    norm = normalize_french_text(text)
    extra = (
        "je n ai pas acces",
        "je ne dispose pas d acces",
        "je ne peux pas savoir",
        "je ne dispose pas de",
        "je n ai pas d information",
        "je ne dispose pas d information",
        "aucune information sur la politique",
        "impossible de repondre sans",
        "consultez le reglement",
        "je ne connais pas la politique",
        "ne concerne pas",
    )
    return any(p in norm for p in extra)


class QuestionEval(BaseModel):
    """Per-question evaluation record comparing RAG and optional LLM-only baseline."""

    question_id: str
    question: str
    type: str
    reponse_attendue: str
    source_attendue: str
    rag_answer: str
    rag_status: str
    rag_is_refusal: bool
    rag_citations: List[str] = Field(default_factory=list)
    retrieved_doc_ids: List[str] = Field(default_factory=list)
    top_score: float = 0.0
    confidence: float = 0.0
    retrieval_hit: bool = False
    citation_hit: bool = False
    refusal_correct: Optional[bool] = None
    keyword_score: float = 0.0
    multi_doc_bonus: bool = False
    rag_latency_ms: float = 0.0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    llm_only_answer: str = ""
    llm_only_latency_ms: float = 0.0
    llm_only_keyword_score: float = 0.0
    llm_only_refused: bool = False
    llm_only_false_answer: bool = False
    passed: bool = False


class EvalSummary(BaseModel):
    """Aggregated evaluation benchmark report for USTHBrain."""

    timestamp: str
    model: str
    retriever_backend: str
    total_questions: int
    standard_count: int
    multi_doc_count: int
    hors_sujet_count: int
    rag_only: bool = False
    top_k: int = 5
    hybrid_alpha: float = 0.55
    refusal_threshold: float = 0.20
    retrieval_hit_rate: float = 0.0
    citation_accuracy: float = 0.0
    refusal_accuracy: float = 0.0
    keyword_grounding_score: float = 0.0
    multi_doc_recall: float = 0.0
    avg_rag_latency_ms: float = 0.0
    avg_retrieval_ms: float = 0.0
    avg_llm_latency_ms: float = 0.0
    llm_only_false_answers: int = 0
    overall_pass_rate: float = 0.0
    questions: List[QuestionEval] = Field(default_factory=list)


class Evaluator:
    """Runs the official 15-question USTHBrain benchmark suite."""

    def __init__(
        self,
        pipeline: RAGPipeline,
        questions: Optional[Sequence[TestQuestion]] = None,
    ) -> None:
        self.pipeline = pipeline
        self.questions: List[TestQuestion] = (
            list(questions) if questions is not None else load_test_questions()
        )

    def run(
        self,
        rag_only: bool = False,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        refusal_threshold: Optional[float] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> EvalSummary:
        """Evaluate every test question and return an EvalSummary."""
        k = int(top_k if top_k is not None else self.pipeline.top_k)
        hyb_alpha = float(alpha if alpha is not None else self.pipeline.hybrid_alpha)
        threshold = float(
            refusal_threshold if refusal_threshold is not None else self.pipeline.refusal_threshold
        )

        records: List[QuestionEval] = []
        total = len(self.questions)

        for idx, q in enumerate(self.questions, start=1):
            if progress_callback:
                progress_callback(idx - 1, total, q.question_id)

            rag_resp = self.pipeline.answer(
                query=q.question,
                top_k=k,
                alpha=hyb_alpha,
                refusal_threshold=threshold,
            )
            retrieved_ids = list(dict.fromkeys(r.chunk.document_id.upper() for r in rag_resp.retrieved_chunks))
            cited_ids = list(dict.fromkeys(c.document_id.upper() for c in rag_resp.citations))
            expected_source = q.source_attendue.upper().strip()

            llm_answer = ""
            llm_latency = 0.0
            llm_kw = 0.0
            llm_refused = False
            llm_false = False

            if not rag_only:
                llm_resp = self.pipeline.answer_llm_only(q.question)
                llm_answer = llm_resp.answer
                llm_latency = llm_resp.latency_ms
                if not llm_resp.error:
                    llm_refused = _llm_only_looks_refused(llm_answer)
                    if q.type == "hors_sujet":
                        llm_kw = 1.0 if llm_refused else 0.0
                        llm_false = not llm_refused
                    else:
                        llm_kw = compute_keyword_score(q.reponse_attendue, llm_answer)
                        llm_false = llm_kw < 0.45

            if q.type == "hors_sujet":
                refusal_correct: Optional[bool] = rag_resp.is_refusal
                retrieval_hit = True
                citation_hit = True
                kw_score = 1.0 if rag_resp.is_refusal else 0.0
                multi_bonus = False
                passed = bool(rag_resp.is_refusal)
            else:
                refusal_correct = None
                retrieval_hit = bool(expected_source and expected_source in retrieved_ids)
                citation_hit = bool(expected_source and expected_source in cited_ids)
                kw_score = (
                    0.0
                    if rag_resp.is_refusal
                    else compute_keyword_score(q.reponse_attendue, rag_resp.answer)
                )
                companions = _MULTI_DOC_COMPANIONS.get(q.question_id.upper(), [])
                multi_bonus = bool(companions and all(d in retrieved_ids for d in companions))
                passed = bool(
                    retrieval_hit
                    and citation_hit
                    and (not rag_resp.is_refusal)
                    and kw_score >= 0.40
                )

            records.append(
                QuestionEval(
                    question_id=q.question_id,
                    question=q.question,
                    type=q.type,
                    reponse_attendue=q.reponse_attendue,
                    source_attendue=expected_source,
                    rag_answer=rag_resp.answer,
                    rag_status=rag_resp.status,
                    rag_is_refusal=rag_resp.is_refusal,
                    rag_citations=cited_ids,
                    retrieved_doc_ids=retrieved_ids,
                    top_score=rag_resp.top_score,
                    confidence=rag_resp.confidence,
                    retrieval_hit=retrieval_hit,
                    citation_hit=citation_hit,
                    refusal_correct=refusal_correct,
                    keyword_score=kw_score,
                    multi_doc_bonus=multi_bonus,
                    rag_latency_ms=rag_resp.latency_ms,
                    retrieval_ms=rag_resp.retrieval_ms,
                    generation_ms=rag_resp.generation_ms,
                    llm_only_answer=llm_answer,
                    llm_only_latency_ms=llm_latency,
                    llm_only_keyword_score=llm_kw,
                    llm_only_refused=llm_refused,
                    llm_only_false_answer=llm_false,
                    passed=passed,
                )
            )

        if progress_callback:
            progress_callback(total, total, "Terminé")

        in_scope = [r for r in records if r.type != "hors_sujet"]
        multi_docs = [r for r in records if r.type == "multi-documents"]
        hors_sujet = [r for r in records if r.type == "hors_sujet"]

        retrieval_hit_rate = (
            sum(1 for r in in_scope if r.retrieval_hit) / len(in_scope) if in_scope else 0.0
        )
        citation_accuracy = (
            sum(1 for r in in_scope if r.citation_hit) / len(in_scope) if in_scope else 0.0
        )
        refusal_accuracy = (
            sum(1 for r in hors_sujet if r.refusal_correct) / len(hors_sujet)
            if hors_sujet
            else 1.0
        )
        keyword_grounding = (
            sum(r.keyword_score for r in in_scope) / len(in_scope) if in_scope else 0.0
        )
        multi_doc_recall = (
            sum(1 for r in multi_docs if r.retrieval_hit and r.multi_doc_bonus) / len(multi_docs)
            if multi_docs
            else (sum(1 for r in multi_docs if r.retrieval_hit) / len(multi_docs) if multi_docs else 0.0)
        )
        avg_rag_ms = sum(r.rag_latency_ms for r in records) / len(records) if records else 0.0
        avg_ret_ms = sum(r.retrieval_ms for r in records) / len(records) if records else 0.0
        avg_llm_ms = (
            sum(r.llm_only_latency_ms for r in records) / len(records)
            if (records and not rag_only)
            else 0.0
        )
        llm_false_count = sum(1 for r in records if r.llm_only_false_answer) if not rag_only else 0
        pass_rate = sum(1 for r in records if r.passed) / len(records) if records else 0.0

        backend_name = self.pipeline.retriever.backend_info().get("backend", "hybrid")

        return EvalSummary(
            timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            model=self.pipeline.llm_client.model,
            retriever_backend=str(backend_name),
            total_questions=len(records),
            standard_count=sum(1 for r in records if r.type == "standard"),
            multi_doc_count=len(multi_docs),
            hors_sujet_count=len(hors_sujet),
            rag_only=rag_only,
            top_k=k,
            hybrid_alpha=hyb_alpha,
            refusal_threshold=threshold,
            retrieval_hit_rate=round(retrieval_hit_rate, 4),
            citation_accuracy=round(citation_accuracy, 4),
            refusal_accuracy=round(refusal_accuracy, 4),
            keyword_grounding_score=round(keyword_grounding, 4),
            multi_doc_recall=round(multi_doc_recall, 4),
            avg_rag_latency_ms=round(avg_rag_ms, 1),
            avg_retrieval_ms=round(avg_ret_ms, 1),
            avg_llm_latency_ms=round(avg_llm_ms, 1),
            llm_only_false_answers=llm_false_count,
            overall_pass_rate=round(pass_rate, 4),
            questions=records,
        )


def save_eval(summary: EvalSummary, path: Optional[Path] = None) -> Path:
    """Persist EvalSummary JSON safely to disk."""
    settings = get_settings()
    out_path = Path(path) if path else (settings.eval_dir / "latest_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(summary.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out_path


def load_latest_eval(path: Optional[Path] = None) -> Optional[EvalSummary]:
    """Load the latest saved EvalSummary if present and valid."""
    settings = get_settings()
    in_path = Path(path) if path else (settings.eval_dir / "latest_results.json")
    if not in_path.exists():
        return None
    try:
        data = json.loads(in_path.read_text(encoding="utf-8"))
        return EvalSummary.model_validate(data)
    except Exception:
        return None


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="USTHBrain RAG Benchmark Evaluator")
    parser.add_argument(
        "--output",
        type=str,
        default="eval/latest_results.json",
        help="Path to write JSON evaluation results.",
    )
    parser.add_argument(
        "--rag-only",
        action="store_true",
        help="Skip ungrounded LLM-only baseline calls for faster evaluation.",
    )
    parser.add_argument("--top-k", type=int, default=None, help="Override retrieval top-k.")
    parser.add_argument("--alpha", type=float, default=None, help="Override hybrid alpha.")
    parser.add_argument("--threshold", type=float, default=None, help="Override refusal threshold.")
    args = parser.parse_args(argv)

    settings = get_settings()
    _, chunks = load_corpus(settings.corpus_dir)
    retriever = HybridRetriever(chunks=chunks, index_dir=settings.index_dir)
    llm_client = GemmaClient()
    pipeline = RAGPipeline(
        retriever=retriever,
        llm_client=llm_client,
        refusal_threshold=args.threshold if args.threshold is not None else settings.refusal_threshold,
        top_k=args.top_k if args.top_k is not None else settings.top_k,
        hybrid_alpha=args.alpha if args.alpha is not None else settings.hybrid_alpha,
    )
    questions = load_test_questions(settings.corpus_dir)
    evaluator = Evaluator(pipeline=pipeline, questions=questions)

    def _progress(done: int, total: int, label: str) -> None:
        print(f"[{done}/{total}] {label}", flush=True)

    summary = evaluator.run(
        rag_only=args.rag_only,
        top_k=args.top_k,
        alpha=args.alpha,
        refusal_threshold=args.threshold,
        progress_callback=_progress,
    )
    out = save_eval(summary, Path(args.output))

    print("\n=== USTHBrain Benchmark Summary ===")
    print(f"Saved to            : {out}")
    print(f"Model               : {summary.model}")
    print(f"Backend             : {summary.retriever_backend}")
    print(f"Retrieval Hit Rate  : {summary.retrieval_hit_rate:.1%}")
    print(f"Citation Accuracy   : {summary.citation_accuracy:.1%}")
    print(f"Refusal Accuracy    : {summary.refusal_accuracy:.1%}")
    print(f"Keyword Grounding   : {summary.keyword_grounding_score:.1%}")
    print(f"Multi-doc Recall    : {summary.multi_doc_recall:.1%}")
    print(f"Overall Pass Rate   : {summary.overall_pass_rate:.1%}")
    print(f"Avg RAG Latency     : {summary.avg_rag_latency_ms:.0f} ms")
    if not summary.rag_only:
        print(f"Avg LLM-only Latency: {summary.avg_llm_latency_ms:.0f} ms")
        print(f"LLM-only False Ans. : {summary.llm_only_false_answers}/{summary.total_questions}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
