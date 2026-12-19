from __future__ import annotations

import re
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Set

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from pydantic import BaseModel, Field

from src.config import REFUSAL_MESSAGE, get_settings
from src.llm_client import GemmaClient, LLMResponse, extract_json_object, strip_reasoning_and_fences
from src.retriever import HybridRetriever, RetrievedChunk, normalize_french_text, tokenize_french


class Citation(BaseModel):
    """A verified institutional citation tied to a retrieved document chunk."""

    document_id: str
    titre: str = ""
    fichier: str = ""
    section: str = ""
    exact_quote: str = ""
    source_url: str = ""
    version: str = ""
    verified: bool = False
    score: float = 0.0


class RAGResponse(BaseModel):
    """Complete structured output from the USTHBrain RAG pipeline."""

    query: str
    answer: str
    status: Literal["answered", "refused_low_score", "refused_llm", "error"]
    is_refusal: bool
    citations: List[Citation] = Field(default_factory=list)
    retrieved_chunks: List[RetrievedChunk] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    top_score: float = Field(default=0.0, ge=0.0, le=1.0)
    latency_ms: float = 0.0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    model: str = ""
    multi_doc: bool = False
    raw_llm_output: str = ""
    notes: str = ""


class LLMOnlyResponse(BaseModel):
    """Baseline ungrounded response from Gemma 4 alone without corpus context."""

    query: str
    answer: str
    latency_ms: float = 0.0
    model: str = ""
    error: Optional[str] = None


class ComparisonResult(BaseModel):
    """Side-by-side comparison between ungrounded LLM and grounded RAG."""

    query: str
    rag: RAGResponse
    llm_only: LLMOnlyResponse


RAG_SYSTEM_PROMPT = f"""Tu es USTHBrain, un assistant documentaire institutionnel strict et fiable de l'université (M2 RCR).

RÈGLES ABSOLUES :
1. Réponds EXCLUSIVEMENT à partir des extraits documentaires fournis dans le bloc CONTEXTE.
2. N'utilise JAMAIS de connaissances externes, de suppositions ou d'extrapolations.
3. Si l'information demandée n'est PAS présente dans les extraits fournis, ou si elle est hors sujet, tu DOIS refuser avec EXACTEMENT la phrase :
   "{REFUSAL_MESSAGE}"
4. Raisonnement factuel autorisé : tu DOIS comparer un seuil numérique explicite (ex. si la règle exige une moyenne >= 12/20 et qu'un étudiant a 11/20, réponds clairement « Non » en citant la règle). Si une question nomme une légère variante d'un réseau ou service clairement décrit dans les extraits (ex. réseau Wi-Fi universitaire « Université-X » vs « X-Campus »), réponds avec les faits présents en précisant le nom exact figurant dans le document.
5. Exhaustivité & multi-documents : lorsque plusieurs extraits apportent des éléments complémentaires sur la question (ex. règle générale + procédure de dérogation jusqu'au 30 septembre dans DOC-002), intègre TOUS les détails pertinents et cite chaque document concerné.
6. Gestion des contradictions et mises à jour : lorsqu'une Note de service ou un document plus récent (ex. DOC-010, 15 septembre 2026) modifie ou contredit un règlement antérieur (ex. DOC-007, 1er septembre 2026), APPLIQUE la règle la plus récente/spécifique en priorité ET mentionne explicitement la règle habituelle ainsi que l'exception/mise à jour, en citant les deux documents.
7. Cite systématiquement chaque affirmation factuelle avec l'identifiant exact du document (ex. DOC-002), le nom exact de la section, et une citation textuelle fidèle (exact_quote) copiée MOT POUR MOT depuis l'extrait fourni.
8. Réponds en français clair, précis, concis et professionnel.

FORMAT DE SORTIE OBLIGATOIRE (JSON uniquement, sans texte avant ni après) :
{{
  "status": "answered" ou "refused",
  "answer": "Réponse concise et exacte en français (ou exactement '{REFUSAL_MESSAGE}' en cas de refus).",
  "citations": [
    {{
      "document_id": "DOC-XXX",
      "section": "Nom exact de la section",
      "exact_quote": "Phrase ou extrait exact copié mot pour mot depuis le document source."
    }}
  ]
}}
En cas de refus, "citations" doit être une liste vide []."""

LLM_ONLY_SYSTEM_PROMPT = (
    "Tu es un assistant généraliste utile. Réponds en français de façon claire et concise "
    "à la question de l'utilisateur sans prétendre avoir accès à des fichiers internes."
)


def _format_context_block(retrieved: Sequence[RetrievedChunk]) -> str:
    blocks: List[str] = []
    for item in retrieved:
        ch = item.chunk
        header = (
            f"[{ch.document_id}] {ch.titre} | Type: {ch.type} | "
            f"Version: {ch.version} | Date: {ch.date_publication} | "
            f"Section: {ch.section} | Fichier: {ch.fichier} | "
            f"Score: {item.combined_score:.3f}"
        )
        blocks.append(f"{header}\n{ch.content.strip()}")
    return "\n\n---\n\n".join(blocks)


def _looks_like_refusal(answer: str) -> bool:
    norm = normalize_french_text(answer)
    refusal_norm = normalize_french_text(REFUSAL_MESSAGE)
    if refusal_norm in norm:
        return True
    triggers = (
        "information non disponible dans les documents",
        "non disponible dans les documents fournis",
        "pas disponible dans les documents fournis",
        "ne figure pas dans les documents fournis",
        "ne figure pas dans le contexte",
        "ne se trouve pas dans les documents",
        "aucune information dans les documents",
        "les documents fournis ne mentionnent pas",
        "les extraits fournis ne mentionnent pas",
        "je ne dispose pas de cette information dans les documents",
    )
    return any(t in norm for t in triggers)


def _verify_quote_against_chunk(quote: str, chunk_text: str) -> bool:
    """Verify verbatim substring or strong normalized token overlap with chunk text."""
    if not quote or not chunk_text:
        return False
    norm_quote = normalize_french_text(quote)
    norm_chunk = normalize_french_text(chunk_text)
    if not norm_quote or not norm_chunk:
        return False
    if norm_quote in norm_chunk:
        return True
    # Allow minor punctuation/ellipsis differences by checking content-token overlap
    q_tokens = tokenize_french(quote, remove_stopwords=True, apply_stemming=True)
    if not q_tokens:
        return False
    c_tokens = set(tokenize_french(chunk_text, remove_stopwords=True, apply_stemming=True))
    overlap = sum(1 for t in q_tokens if t in c_tokens) / max(len(q_tokens), 1)
    return overlap >= 0.65


def _best_sentence_snippet(chunk_text: str, query: str) -> str:
    """Pick the most relevant sentence from a chunk if a citation lacks a quote."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", chunk_text.strip()) if s.strip()]
    if not sentences:
        return chunk_text.strip()[:220]
    q_set = set(tokenize_french(query, remove_stopwords=True, apply_stemming=True))
    best = max(
        sentences,
        key=lambda s: len(q_set & set(tokenize_french(s, remove_stopwords=True, apply_stemming=True))),
    )
    return best[:280]


def format_sources_markdown(resp: RAGResponse) -> str:
    """Render verified citations as clean Markdown for export or Streamlit display."""
    if resp.is_refusal or not resp.citations:
        return "*Aucune source vérifiée (réponse refusée ou non sourcée).*"
    lines: List[str] = []
    for i, cit in enumerate(resp.citations, start=1):
        badge = "Vérifié" if cit.verified else "Partiel"
        header = f"**[{i}] {cit.document_id}** — {cit.titre}"
        meta_parts = [p for p in (f"§ {cit.section}" if cit.section else "", f"v{cit.version}" if cit.version else "", cit.fichier, f"score {cit.score:.2f}", badge) if p]
        lines.append(f"{header} ({' · '.join(meta_parts)})")
        if cit.exact_quote:
            lines.append(f"> {cit.exact_quote}")
        if cit.source_url:
            lines.append(f"  Source : {cit.source_url}")
    return "\n\n".join(lines)


class RAGPipeline:
    """Grounded Retrieval-Augmented Generation pipeline with strict refusal & citation checks."""

    def __init__(
        self,
        retriever: HybridRetriever,
        llm_client: Optional[GemmaClient] = None,
        refusal_threshold: Optional[float] = None,
        top_k: Optional[int] = None,
        hybrid_alpha: Optional[float] = None,
    ) -> None:
        settings = get_settings()
        self.retriever = retriever
        self.llm_client = llm_client or GemmaClient()
        self.refusal_threshold = (
            float(refusal_threshold) if refusal_threshold is not None else float(settings.refusal_threshold)
        )
        self.top_k = int(top_k) if top_k is not None else int(settings.top_k)
        self.hybrid_alpha = float(hybrid_alpha) if hybrid_alpha is not None else float(settings.hybrid_alpha)

    def _verify_and_enrich_citations(
        self,
        raw_citations: Any,
        retrieved: Sequence[RetrievedChunk],
        query: str,
    ) -> List[Citation]:
        """Keep only citations matching retrieved DOC-IDs and verify verbatim quotes."""
        if not isinstance(raw_citations, list):
            return []

        chunks_by_doc: Dict[str, List[RetrievedChunk]] = {}
        for item in retrieved:
            doc_id = item.chunk.document_id.upper().strip()
            chunks_by_doc.setdefault(doc_id, []).append(item)

        verified_list: List[Citation] = []
        seen_keys: Set[tuple] = set()

        for raw in raw_citations:
            if not isinstance(raw, dict):
                continue
            doc_id = str(raw.get("document_id") or "").upper().strip()
            if not doc_id or doc_id not in chunks_by_doc:
                # Drop hallucinated / unretrieved document IDs strictly
                continue

            section_hint = str(raw.get("section") or "").strip()
            quote = str(raw.get("exact_quote") or raw.get("quote") or "").strip()

            candidates = chunks_by_doc[doc_id]
            best_match: Optional[RetrievedChunk] = None
            quote_ok = False

            # First try matching both section and quote
            for cand in candidates:
                full_text = f"{cand.chunk.titre}\n{cand.chunk.section}\n{cand.chunk.content}"
                if quote and _verify_quote_against_chunk(quote, full_text):
                    best_match = cand
                    quote_ok = True
                    break

            # Next try matching section name
            if best_match is None and section_hint:
                norm_hint = normalize_french_text(section_hint)
                for cand in candidates:
                    norm_sec = normalize_french_text(cand.chunk.section)
                    if norm_hint and (norm_hint in norm_sec or norm_sec in norm_hint):
                        best_match = cand
                        break

            # Fallback to highest-scoring retrieved chunk for that DOC-ID
            if best_match is None:
                best_match = max(candidates, key=lambda c: c.combined_score)

            ch = best_match.chunk
            if quote and not quote_ok:
                full_text = f"{ch.titre}\n{ch.section}\n{ch.content}"
                quote_ok = _verify_quote_against_chunk(quote, full_text)
            if not quote:
                quote = _best_sentence_snippet(ch.content, query)
                quote_ok = True

            dedupe_key = (doc_id, ch.section, quote[:80].lower())
            if dedupe_key in seen_keys:
                continue
            seen_keys.add(dedupe_key)

            verified_list.append(
                Citation(
                    document_id=ch.document_id,
                    titre=ch.titre,
                    fichier=ch.fichier,
                    section=ch.section or section_hint,
                    exact_quote=quote,
                    source_url=ch.source_url,
                    version=ch.version,
                    verified=quote_ok,
                    score=round(float(best_match.combined_score), 4),
                )
            )
        return verified_list

    def _compute_confidence(
        self,
        top_score: float,
        citations: Sequence[Citation],
        is_refusal: bool,
    ) -> float:
        if is_refusal:
            return 0.0
        if not citations:
            return round(max(0.0, min(top_score * 0.65, 0.65)), 3)
        verified_ratio = sum(1 for c in citations if c.verified) / len(citations)
        conf = 0.55 * top_score + 0.35 * verified_ratio + 0.10 * min(len(citations) / 2.0, 1.0)
        return round(float(max(0.0, min(conf, 1.0))), 3)

    def answer(
        self,
        query: str,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        refusal_threshold: Optional[float] = None,
        temperature: float = 0.1,
        diversify_docs: bool = True,
    ) -> RAGResponse:
        """Execute hybrid retrieval, refusal gate, Gemma generation, and citation verification."""
        t_total_start = time.perf_counter()
        k = int(top_k if top_k is not None else self.top_k)
        hyb_alpha = float(alpha if alpha is not None else self.hybrid_alpha)
        threshold = float(refusal_threshold if refusal_threshold is not None else self.refusal_threshold)

        # 1. Hybrid Retrieval
        t_ret_start = time.perf_counter()
        retrieved = self.retriever.retrieve(
            query=query,
            top_k=k,
            alpha=hyb_alpha,
            diversify_docs=diversify_docs,
        )
        retrieval_ms = (time.perf_counter() - t_ret_start) * 1000.0
        top_score = float(retrieved[0].combined_score) if retrieved else 0.0

        # 2. Pre-LLM Refusal Gate (zero hallucination on out-of-scope queries)
        if not retrieved or top_score < threshold:
            total_ms = (time.perf_counter() - t_total_start) * 1000.0
            return RAGResponse(
                query=query,
                answer=REFUSAL_MESSAGE,
                status="refused_low_score",
                is_refusal=True,
                citations=[],
                retrieved_chunks=retrieved,
                confidence=0.0,
                top_score=round(top_score, 4),
                latency_ms=round(total_ms, 1),
                retrieval_ms=round(retrieval_ms, 1),
                generation_ms=0.0,
                model=self.llm_client.model,
                multi_doc=False,
                raw_llm_output="",
                notes=f"Refus pré-LLM : score maximal ({top_score:.3f}) inférieur au seuil ({threshold:.2f}).",
            )

        # 3. Grounded LLM Generation via LangChain LCEL chain (ChatPromptTemplate | Runnable)
        context_str = _format_context_block(retrieved)
        prompt_template = ChatPromptTemplate.from_messages(
            [
                ("system", "{system_prompt}"),
                (
                    "human",
                    "CONTEXTE DOCUMENTAIRE :\n{context}\n\n"
                    "QUESTION DE L'UTILISATEUR :\n{question}\n\n"
                    "Réponds strictement au format JSON demandé.",
                ),
            ]
        )

        def _invoke_client(prompt_value: Any) -> LLMResponse:
            role_map = {"system": "system", "human": "user", "ai": "assistant"}
            messages = [
                {
                    "role": role_map.get(getattr(m, "type", "human"), "user"),
                    "content": str(getattr(m, "content", "")),
                }
                for m in prompt_value.to_messages()
            ]
            return self.llm_client.chat(
                messages=messages,
                temperature=temperature,
                max_tokens=1024,
                json_mode=True,
            )

        lcel_chain = prompt_template | RunnableLambda(_invoke_client)
        llm_resp: LLMResponse = lcel_chain.invoke(
            {
                "system_prompt": RAG_SYSTEM_PROMPT,
                "context": context_str,
                "question": query,
            }
        )
        generation_ms = llm_resp.latency_ms
        total_ms = (time.perf_counter() - t_total_start) * 1000.0

        if llm_resp.error:
            return RAGResponse(
                query=query,
                answer=f"Erreur lors de l'appel au modèle LLM : {llm_resp.error}",
                status="error",
                is_refusal=False,
                citations=[],
                retrieved_chunks=retrieved,
                confidence=0.0,
                top_score=round(top_score, 4),
                latency_ms=round(total_ms, 1),
                retrieval_ms=round(retrieval_ms, 1),
                generation_ms=round(generation_ms, 1),
                model=llm_resp.model or self.llm_client.model,
                multi_doc=False,
                raw_llm_output="",
                notes=llm_resp.error,
            )

        # 4. Strict JSON Parsing & Citation Verification
        parsed = extract_json_object(llm_resp.text)
        notes = ""
        if parsed is not None:
            raw_status = str(parsed.get("status") or "").strip().lower()
            answer_text = str(parsed.get("answer") or "").strip()
            raw_citations = parsed.get("citations") or []
            if raw_status == "refused" or _looks_like_refusal(answer_text) or not answer_text:
                return RAGResponse(
                    query=query,
                    answer=REFUSAL_MESSAGE,
                    status="refused_llm",
                    is_refusal=True,
                    citations=[],
                    retrieved_chunks=retrieved,
                    confidence=0.0,
                    top_score=round(top_score, 4),
                    latency_ms=round(total_ms, 1),
                    retrieval_ms=round(retrieval_ms, 1),
                    generation_ms=round(generation_ms, 1),
                    model=llm_resp.model or self.llm_client.model,
                    multi_doc=False,
                    raw_llm_output=llm_resp.text,
                    notes="Refus décidé par le LLM (information absente des extraits).",
                )
            citations = self._verify_and_enrich_citations(raw_citations, retrieved, query)
            dropped_count = (len(raw_citations) if isinstance(raw_citations, list) else 0) - len(citations)
            if dropped_count > 0:
                notes = f"{dropped_count} citation(s) non vérifiable(s) ou hors contexte retirée(s)."
        else:
            # Graceful fallback if gateway returned plain text instead of JSON
            cleaned = strip_reasoning_and_fences(llm_resp.text).strip()
            notes = "Sortie LLM non JSON : analyse de secours appliquée."
            if not cleaned or _looks_like_refusal(cleaned):
                return RAGResponse(
                    query=query,
                    answer=REFUSAL_MESSAGE,
                    status="refused_llm",
                    is_refusal=True,
                    citations=[],
                    retrieved_chunks=retrieved,
                    confidence=0.0,
                    top_score=round(top_score, 4),
                    latency_ms=round(total_ms, 1),
                    retrieval_ms=round(retrieval_ms, 1),
                    generation_ms=round(generation_ms, 1),
                    model=llm_resp.model or self.llm_client.model,
                    multi_doc=False,
                    raw_llm_output=llm_resp.text,
                    notes=notes,
                )
            answer_text = cleaned
            citations = []
            # Extract any DOC-XXX mentions strictly present in retrieved context
            mentioned = sorted(set(re.findall(r"\bDOC-\d{3}\b", cleaned.upper())))
            if mentioned:
                pseudo = [{"document_id": d, "section": "", "exact_quote": ""} for d in mentioned]
                citations = self._verify_and_enrich_citations(pseudo, retrieved, query)

        distinct_docs = {c.document_id for c in citations}
        multi_doc = len(distinct_docs) > 1
        confidence = self._compute_confidence(top_score=top_score, citations=citations, is_refusal=False)

        return RAGResponse(
            query=query,
            answer=answer_text,
            status="answered",
            is_refusal=False,
            citations=citations,
            retrieved_chunks=retrieved,
            confidence=confidence,
            top_score=round(top_score, 4),
            latency_ms=round(total_ms, 1),
            retrieval_ms=round(retrieval_ms, 1),
            generation_ms=round(generation_ms, 1),
            model=llm_resp.model or self.llm_client.model,
            multi_doc=multi_doc,
            raw_llm_output=llm_resp.text,
            notes=notes,
        )

    def answer_llm_only(self, query: str, temperature: float = 0.2) -> LLMOnlyResponse:
        """Query Gemma 4 directly via LangChain LCEL WITHOUT any corpus context."""
        prompt_template = ChatPromptTemplate.from_messages(
            [("system", "{system_prompt}"), ("human", "{question}")]
        )

        def _invoke_direct(prompt_value: Any) -> LLMResponse:
            role_map = {"system": "system", "human": "user", "ai": "assistant"}
            messages = [
                {
                    "role": role_map.get(getattr(m, "type", "human"), "user"),
                    "content": str(getattr(m, "content", "")),
                }
                for m in prompt_value.to_messages()
            ]
            return self.llm_client.chat(
                messages=messages,
                temperature=temperature,
                max_tokens=768,
                json_mode=False,
            )

        resp: LLMResponse = (prompt_template | RunnableLambda(_invoke_direct)).invoke(
            {"system_prompt": LLM_ONLY_SYSTEM_PROMPT, "question": query}
        )
        answer = strip_reasoning_and_fences(resp.text).strip() if resp.text else ""
        if resp.error and not answer:
            answer = f"Erreur LLM seul : {resp.error}"
        return LLMOnlyResponse(
            query=query,
            answer=answer,
            latency_ms=resp.latency_ms,
            model=resp.model or self.llm_client.model,
            error=resp.error,
        )

    def compare(
        self,
        query: str,
        top_k: Optional[int] = None,
        alpha: Optional[float] = None,
        refusal_threshold: Optional[float] = None,
        temperature: float = 0.1,
    ) -> ComparisonResult:
        """Run both RAGPipeline and ungrounded Gemma 4 side-by-side."""
        rag_resp = self.answer(
            query=query,
            top_k=top_k,
            alpha=alpha,
            refusal_threshold=refusal_threshold,
            temperature=temperature,
        )
        llm_resp = self.answer_llm_only(query=query, temperature=max(0.2, temperature))
        return ComparisonResult(query=query, rag=rag_resp, llm_only=llm_resp)
