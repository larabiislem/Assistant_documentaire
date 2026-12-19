"""Reusable executive UI components for USTHBrain (Streamlit + HTML/SVG)."""
from __future__ import annotations

import html
import re
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd
import streamlit as st

from src.ui_theme import (
    AMBER,
    BLUE_LIGHT,
    BLUE_PRIMARY,
    EMERALD,
    GOLD_ACCENT,
    GOLD_SOFT,
    ROSE,
    TEXT_DIM,
    TEXT_MUTED,
    TEXT_PRIMARY,
    get_logo_svg,
    icon_svg,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def esc(text: Any) -> str:
    """Safely HTML-escape any value."""
    return html.escape(str(text if text is not None else ""), quote=True)


def safe_get(obj: Any, key: str, default: Any = None) -> Any:
    """Read an attribute or dict key seamlessly (Pydantic models or dicts)."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _format_answer_html(text: str) -> str:
    """Convert light Markdown (bold, code, bullet lines, paragraphs) to safe HTML."""
    escaped = esc(text or "")
    # Inline bold **...** and code `...`
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(
        r"`([^`]+)`",
        r'<code style="background:rgba(37,99,235,0.18);padding:0.08rem 0.35rem;border-radius:5px;font-size:0.86em;color:#BAE6FD;">\1</code>',
        escaped,
    )
    # Highlight DOC-XXX tokens as subtle monospace chips inside answer text
    escaped = re.sub(
        r"\b(DOC-\d{3})\b",
        r'<span style="font-family:var(--ub-font-mono);font-size:0.82em;padding:0.05rem 0.38rem;border-radius:5px;background:rgba(212,175,55,0.14);border:1px solid rgba(212,175,55,0.32);color:#E7C96B;">\1</span>',
        escaped,
    )
    paragraphs = [p.strip() for p in escaped.split("\n\n") if p.strip()]
    if not paragraphs:
        return f"<p>{escaped}</p>"
    parts: List[str] = []
    for para in paragraphs:
        lines = para.split("\n")
        if all(re.match(r"^[-•*]\s+", ln.strip()) for ln in lines):
            list_items: List[str] = []
            for ln in lines:
                cleaned_ln = re.sub(r"^[-•*]\s+", "", ln.strip())
                list_items.append(f"<li style='margin:0.18rem 0;'>{cleaned_ln}</li>")
            items = "".join(list_items)
            parts.append(f"<ul style='margin:0.35rem 0 0.5rem 1.15rem;padding:0;'>{items}</ul>")
        else:
            parts.append(f"<p>{'<br/>'.join(lines)}</p>")
    return "".join(parts)


def _doc_type_pill_class(doc_type: str) -> str:
    t = (doc_type or "").lower()
    if "règlement" in t or "reglement" in t:
        return "ub-pill-blue"
    if "procédure" in t or "procedure" in t:
        return "ub-pill-emerald"
    if "note" in t:
        return "ub-pill-amber"
    return "ub-pill-slate"


# ---------------------------------------------------------------------------
# Brand, Hero & Section Headers
# ---------------------------------------------------------------------------
def render_sidebar_brand(app_name: str = "USTHBrain") -> None:
    """Render the USTHBrain hexagonal crest and subtitle at the top of the sidebar."""
    logo = get_logo_svg(40)
    st.markdown(
        f"""
        <div class="ub-brand">
          {logo}
          <div>
            <div class="ub-brand-title">{esc(app_name)}</div>
            <div class="ub-brand-sub">USTHB · M2 RCR · RAG</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_status(
    top_k: int,
    alpha: float,
    threshold: float,
    api_configured: bool,
    model_name: str,
    doc_count: int,
    chunk_count: int,
) -> None:
    """Render compact live configuration telemetry at the bottom of the sidebar."""
    dot_cls = "ub-dot-online" if api_configured else "ub-dot-amber"
    api_label = "Configurée" if api_configured else "Clé absente"
    short_model = model_name.split("/")[-1] if model_name else "Gemma 4"
    st.markdown(
        f"""
        <div class="ub-sidebar-footer">
          <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:0.45rem;padding-bottom:0.38rem;border-bottom:1px solid rgba(148,163,184,0.10);">
            <span style="display:inline-flex;align-items:center;gap:0.42rem;font-weight:600;color:{TEXT_PRIMARY};font-size:0.74rem;">
              <span class="ub-dot {dot_cls}"></span>{esc(short_model)}
            </span>
            <span style="font-size:0.68rem;color:{TEXT_DIM};">{esc(api_label)}</span>
          </div>
          <div class="ub-sidebar-row"><span class="ub-sidebar-key">Corpus</span><span class="ub-sidebar-val">{doc_count} docs · {chunk_count} chunks</span></div>
          <div class="ub-sidebar-row"><span class="ub-sidebar-key">Top-K</span><span class="ub-sidebar-val">{top_k}</span></div>
          <div class="ub-sidebar-row"><span class="ub-sidebar-key">Hybride α</span><span class="ub-sidebar-val">{alpha:.2f}</span></div>
          <div class="ub-sidebar-row"><span class="ub-sidebar-key">Seuil refus τ</span><span class="ub-sidebar-val">{threshold:.2f}</span></div>
          <div style="margin-top:0.55rem;padding-top:0.42rem;border-top:1px solid rgba(212,175,55,0.15);font-size:0.67rem;color:{TEXT_DIM};text-align:center;letter-spacing:0.04em;">
            USTHB · Bab Ezzouar, Alger · 2026
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_hero_header(
    doc_count: int,
    chunk_count: int,
    backend_label: str,
    model_name: str,
    is_online: bool,
) -> None:
    """Render the compact executive hero header for the primary Assistant view."""
    logo = get_logo_svg(50)
    dot_cls = "ub-dot-online" if is_online else "ub-dot-amber"
    short_model = model_name.split("/")[-1] if model_name else "Gemma 4 31B"
    online_text = f"{short_model} · Prêt" if is_online else f"{short_model} · Hors ligne"
    st.markdown(
        f"""
        <div class="ub-hero">
          <div class="ub-hero-row">
            <div class="ub-hero-left">
              {logo}
              <div>
                <div class="ub-hero-kicker">Université des Sciences et de la Technologie Houari Boumediene · M2 RCR</div>
                <div class="ub-hero-title">USTHBrain</div>
                <div class="ub-hero-tagline">« Réponses vérifiées, sources citées, zéro hallucination »</div>
              </div>
            </div>
            <div class="ub-hero-badges">
              <span class="ub-pill ub-pill-gold ub-pill-mono">{icon_svg("book", 13, GOLD_SOFT)} {doc_count} docs officiels</span>
              <span class="ub-pill ub-pill-blue ub-pill-mono">{icon_svg("layers", 13, "#7DD3FC")} {chunk_count} passages</span>
              <span class="ub-pill ub-pill-slate ub-pill-mono">{icon_svg("database", 13, "#CBD5E1")} {esc(backend_label)}</span>
              <span class="ub-pill {'ub-pill-emerald' if is_online else 'ub-pill-amber'} ub-pill-mono"><span class="ub-dot {dot_cls}"></span>{esc(online_text)}</span>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(
    title: str,
    subtitle: str,
    icon_key: str = "sparkles",
    badge_text: Optional[str] = None,
    badge_class: str = "ub-pill-gold",
) -> None:
    """Render a refined page section header."""
    badge_html = f'<span class="ub-pill {badge_class} ub-pill-mono">{esc(badge_text)}</span>' if badge_text else ""
    st.markdown(
        f"""
        <div class="ub-section-hdr">
          <div>
            <div class="ub-section-title">{icon_svg(icon_key, 20, GOLD_SOFT)}<span>{esc(title)}</span></div>
            <div class="ub-section-sub">{esc(subtitle)}</div>
          </div>
          {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Banners & KPI Cards
# ---------------------------------------------------------------------------
def render_status_banner(kind: str, title: str, message: str) -> None:
    """Render an inline status banner (info, success, warning, error)."""
    icon_map = {
        "info": ("info", "#7DD3FC"),
        "success": ("check", "#6EE7B7"),
        "warning": ("warning", "#FCD34D"),
        "error": ("shield_off", "#FDA4AF"),
    }
    icon_name, color = icon_map.get(kind, ("info", "#7DD3FC"))
    st.markdown(
        f"""
        <div class="ub-banner ub-banner-{esc(kind)}">
          <div style="margin-top:0.1rem;">{icon_svg(icon_name, 16, color)}</div>
          <div>
            <strong style="color:{TEXT_PRIMARY};">{esc(title)}</strong><br/>
            <span>{esc(message)}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    sublabel: str = "",
    accent: str = "blue",
    icon_key: str = "chart",
) -> None:
    """Render an executive glassmorphic KPI card."""
    color_map = {
        "blue": (BLUE_LIGHT, f"linear-gradient(90deg, {BLUE_PRIMARY}, {BLUE_LIGHT})"),
        "gold": (GOLD_SOFT, f"linear-gradient(90deg, {GOLD_ACCENT}, {GOLD_SOFT})"),
        "emerald": (EMERALD, "linear-gradient(90deg, #059669, #34D399)"),
        "amber": (AMBER, "linear-gradient(90deg, #D97706, #FBBF24)"),
        "rose": (ROSE, "linear-gradient(90deg, #E11D48, #FB7185)"),
    }
    ico_color, bar_grad = color_map.get(accent, color_map["blue"])
    st.markdown(
        f"""
        <div class="ub-kpi">
          <div class="ub-kpi-top">
            <span class="ub-kpi-label">{esc(label)}</span>
            {icon_svg(icon_key, 15, ico_color)}
          </div>
          <div class="ub-kpi-value">{esc(value)}</div>
          <div class="ub-kpi-sub">{esc(sublabel)}</div>
          <div class="ub-kpi-accent-bar" style="background:{bar_grad};"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Chat Messages & Verified RAG Response Card
# ---------------------------------------------------------------------------
def render_user_message(text: str) -> None:
    """Render a right-aligned user question bubble."""
    st.markdown(
        f"""
        <div class="ub-msg-user">
          <div>
            <div class="ub-msg-user-role">Vous</div>
            <div class="ub-msg-user-bubble">{esc(text)}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_citation_pills_html(citations: Sequence[Any]) -> str:
    if not citations:
        return ""
    pills: List[str] = []
    for c in citations:
        doc_id = esc(safe_get(c, "document_id", "DOC-???"))
        section = str(safe_get(c, "section", "") or "").strip()
        version = str(safe_get(c, "version", "") or "").strip()
        verified = bool(safe_get(c, "verified", True))
        parts = [doc_id]
        if section:
            short_sec = section if len(section) <= 28 else section[:26].rstrip() + "…"
            parts.append(f"§ {esc(short_sec)}")
        if version:
            parts.append(f"v{esc(version)}")
        label = " · ".join(parts)
        cls = "ub-cite-pill ub-cite-pill-gold" if verified else "ub-cite-pill"
        ico = icon_svg("shield" if verified else "doc", 12, GOLD_SOFT if verified else "#7DD3FC")
        pills.append(f'<span class="{cls}">{ico}{label}</span>')
    return f'<div class="ub-cite-row">{"".join(pills)}</div>'


def _render_meter_html(label: str, score: float, threshold: float, color: str) -> str:
    clamped_score = max(0.0, min(1.0, float(score or 0.0)))
    clamped_thresh = max(0.0, min(1.0, float(threshold or 0.2)))
    pct = clamped_score * 100.0
    t_pct = clamped_thresh * 100.0
    return (
        f'<div class="ub-meter-wrap">'
        f'  <span class="ub-meter-label">{esc(label)}</span>'
        f'  <div class="ub-meter-track">'
        f'    <div class="ub-meter-fill" style="width:{pct:.1f}%;background:{color};"></div>'
        f'    <div class="ub-meter-thresh" style="left:{t_pct:.1f}%;" title="Seuil de refus τ = {clamped_thresh:.2f}"></div>'
        f'  </div>'
        f'  <span class="ub-pill ub-pill-slate ub-pill-mono">{clamped_score:.3f} <span style="color:{TEXT_DIM};">/ τ {clamped_thresh:.2f}</span></span>'
        f'</div>'
    )


def render_rag_response(
    resp: Any,
    threshold: float = 0.20,
    key_prefix: str = "msg_0",
    show_export: bool = True,
) -> None:
    """Render a full USTHBrain RAGResponse with citation pills, excerpts, and trace."""
    status = str(safe_get(resp, "status", "error"))
    is_refusal = bool(safe_get(resp, "is_refusal", False))
    answer = str(safe_get(resp, "answer", "") or "")
    citations = list(safe_get(resp, "citations", []) or [])
    retrieved = list(safe_get(resp, "retrieved_chunks", []) or [])
    confidence = float(safe_get(resp, "confidence", 0.0) or 0.0)
    top_score = float(safe_get(resp, "top_score", 0.0) or 0.0)
    latency_ms = float(safe_get(resp, "latency_ms", 0.0) or 0.0)
    retrieval_ms = float(safe_get(resp, "retrieval_ms", 0.0) or 0.0)
    generation_ms = float(safe_get(resp, "generation_ms", 0.0) or 0.0)
    multi_doc = bool(safe_get(resp, "multi_doc", False)) or len({safe_get(c, "document_id") for c in citations}) > 1
    model = str(safe_get(resp, "model", "") or "Gemma 4 31B").split("/")[-1]
    notes = str(safe_get(resp, "notes", "") or "")

    latency_badge = (
        f'<span class="ub-pill ub-pill-slate ub-pill-mono">'
        f'{icon_svg("clock", 12, TEXT_MUTED)} '
        f'{retrieval_ms:.0f} ms ret + {generation_ms:.0f} ms LLM'
        f'</span>'
    )

    if status == "error":
        render_status_banner(
            "error",
            "Service momentanément indisponible",
            answer or "Impossible d'obtenir une réponse du modèle LLM. Vérifiez la configuration API dans Architecture & Paramètres.",
        )
    elif is_refusal:
        reason_label = (
            "Score sous le seuil de refus (pré-LLM)"
            if status == "refused_low_score"
            else "Refus de sécurité vérifié (post-LLM)"
        )
        meter = _render_meter_html("Score max vs seuil τ", top_score, threshold, ROSE)
        st.markdown(
            f"""
            <div class="ub-refusal-card">
              <div class="ub-answer-hdr">
                <div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap;">
                  <span class="ub-pill ub-pill-rose">{icon_svg("ban", 12, "#FDA4AF")} Hors sujet / Refusé</span>
                  <span class="ub-pill ub-pill-slate">{esc(reason_label)}</span>
                </div>
                {latency_badge}
              </div>
              <div class="ub-refusal-title">{esc(answer or "Information non disponible dans les documents fournis.")}</div>
              <div class="ub-refusal-note">
                Conformément à la politique zéro-hallucination d'<strong>USTHBrain</strong>, aucune réponse n'est inventée lorsqu'aucun passage officiel n'atteint le niveau de pertinence requis.
                {f"<br/><span style='color:{TEXT_DIM};font-size:0.78rem;'>Note : {esc(notes)}</span>" if notes else ""}
              </div>
              {meter}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        card_cls = "ub-answer-card ub-answer-card-multi" if multi_doc else "ub-answer-card"
        multi_badge = (
            f'<span class="ub-pill ub-pill-amber">{icon_svg("layers", 12, "#FCD34D")} Multi-documents</span>'
            if multi_doc
            else ""
        )
        n_verified = sum(1 for c in citations if safe_get(c, "verified", True))
        cite_count_pill = (
            f'<span class="ub-pill ub-pill-blue ub-pill-mono">{n_verified}/{len(citations)} vérifiée(s)</span>'
            if citations
            else ""
        )
        meter_val = confidence if confidence > 0 else top_score
        meter_color = f"linear-gradient(90deg, {BLUE_PRIMARY}, {EMERALD})" if not multi_doc else f"linear-gradient(90deg, {GOLD_ACCENT}, {AMBER})"
        meter = _render_meter_html("Indice d'ancrage", meter_val, threshold, meter_color)
        pills_html = _render_citation_pills_html(citations)
        st.markdown(
            f"""
            <div class="{card_cls}">
              <div class="ub-answer-hdr">
                <div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap;">
                  <span class="ub-pill ub-pill-emerald">{icon_svg("shield", 12, "#6EE7B7")} Vérifié &amp; Sourcé</span>
                  {multi_badge}
                  {cite_count_pill}
                  <span class="ub-pill ub-pill-slate ub-pill-mono">{esc(model)}</span>
                </div>
                {latency_badge}
              </div>
              <div class="ub-answer-body">{_format_answer_html(answer)}</div>
              {pills_html}
              {meter}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Extraits officiels vérifiés
    if citations:
        with st.expander(f"Extraits officiels vérifiés ({len(citations)})", expanded=not is_refusal):
            for c in citations:
                doc_id = esc(safe_get(c, "document_id", "DOC-???"))
                titre = esc(safe_get(c, "titre", "Document officiel"))
                section = esc(safe_get(c, "section", "Section"))
                version = esc(safe_get(c, "version", "—"))
                fichier = esc(safe_get(c, "fichier", ""))
                source_url = str(safe_get(c, "source_url", "") or "").strip()
                quote = str(safe_get(c, "exact_quote", "") or "").strip()
                verified = bool(safe_get(c, "verified", True))
                score = float(safe_get(c, "score", 0.0) or 0.0)
                badge = (
                    f'<span class="ub-pill ub-pill-emerald">{icon_svg("shield", 11, "#6EE7B7")} Vérifié</span>'
                    if verified
                    else f'<span class="ub-pill ub-pill-amber">{icon_svg("warning", 11, "#FCD34D")} Partiel</span>'
                )
                link_html = (
                    f'<a href="{esc(source_url)}" target="_blank" style="color:#7DD3FC;text-decoration:none;display:inline-flex;align-items:center;gap:0.25rem;">Source {icon_svg("external", 11, "#7DD3FC")}</a>'
                    if source_url.startswith("http")
                    else ""
                )
                st.markdown(
                    f"""
                    <div class="ub-quote-card">
                      <div class="ub-quote-hdr">
                        <div>
                          <span class="ub-quote-doc">{doc_id}</span>
                          <span style="color:{TEXT_PRIMARY};font-size:0.84rem;font-weight:600;margin-left:0.45rem;">{titre}</span>
                          <span style="color:{TEXT_MUTED};font-size:0.78rem;margin-left:0.35rem;">· § {section}</span>
                        </div>
                        <div style="display:flex;align-items:center;gap:0.4rem;">
                          <span class="ub-pill ub-pill-slate ub-pill-mono">score {score:.3f}</span>
                          {badge}
                        </div>
                      </div>
                      <div class="ub-quote-text">« {esc(quote) if quote else "Extrait non spécifié"} »</div>
                      <div class="ub-quote-meta">
                        <span>v{version}</span>
                        {f"<span>{fichier}</span>" if fichier else ""}
                        {link_html}
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # Trace de recherche hybride
    if retrieved:
        with st.expander(
            f"Trace de recherche hybride (Dense + BM25 + RRF · {len(retrieved)} passages · {retrieval_ms:.0f} ms)",
            expanded=False,
        ):
            rows: List[Dict[str, Any]] = []
            for r in retrieved:
                ch = safe_get(r, "chunk")
                terms = list(safe_get(r, "matched_terms", []) or [])
                rows.append(
                    {
                        "Rang": int(safe_get(r, "rank", 0) or 0),
                        "Doc": str(safe_get(ch, "document_id", "")),
                        "Section": str(safe_get(ch, "section", ""))[:42],
                        "Dense": round(float(safe_get(r, "dense_score", 0.0) or 0.0), 4),
                        "BM25": round(float(safe_get(r, "bm25_score", 0.0) or 0.0), 4),
                        "RRF": round(float(safe_get(r, "rrf_score", 0.0) or 0.0), 4),
                        "Combiné": round(float(safe_get(r, "combined_score", 0.0) or 0.0), 4),
                        "Termes matchés": ", ".join(terms[:8]) if terms else "—",
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    # Per-message export button
    if show_export and status != "error":
        md = format_answer_export_markdown(resp)
        col_sp, col_btn = st.columns([5, 1.3])
        with col_btn:
            st.download_button(
                label="Exporter .md",
                data=md,
                file_name=f"usthbrain_reponse_{key_prefix}.md",
                mime="text/markdown",
                key=f"dl_{key_prefix}",
                use_container_width=True,
            )


# ---------------------------------------------------------------------------
# Duel Side-by-Side Comparison
# ---------------------------------------------------------------------------
def render_duel_panel(comparison: Any, threshold: float = 0.20) -> None:
    """Render the split-screen comparison between LLM seul and USTHBrain RAG."""
    llm_only = safe_get(comparison, "llm_only")
    rag = safe_get(comparison, "rag")
    query = str(safe_get(comparison, "query", "") or "")

    llm_lat = float(safe_get(llm_only, "latency_ms", 0.0) or 0.0)
    llm_text = str(safe_get(llm_only, "answer", safe_get(llm_only, "text", "")) or "")
    llm_err = safe_get(llm_only, "error")
    llm_model = str(safe_get(llm_only, "model", "Gemma 4 31B") or "Gemma 4 31B").split("/")[-1]

    rag_lat = float(safe_get(rag, "latency_ms", 0.0) or 0.0)
    rag_ret_ms = float(safe_get(rag, "retrieval_ms", 0.0) or 0.0)
    rag_gen_ms = float(safe_get(rag, "generation_ms", 0.0) or 0.0)
    rag_cites = list(safe_get(rag, "citations", []) or [])
    rag_is_refusal = bool(safe_get(rag, "is_refusal", False))
    rag_verified = sum(1 for c in rag_cites if safe_get(c, "verified", True))

    rag_verdict = (
        f'<span class="ub-pill ub-pill-rose">{icon_svg("ban", 12, "#FDA4AF")} Refusé (anti-hallucination)</span>'
        if rag_is_refusal
        else f'<span class="ub-pill ub-pill-emerald">{icon_svg("shield", 12, "#6EE7B7")} {rag_verified} source(s) vérifiée(s)</span>'
    )
    delta_lat = rag_lat - llm_lat
    delta_str = f"+{delta_lat:.0f} ms" if delta_lat >= 0 else f"{delta_lat:.0f} ms"

    # Delta summary banner
    st.markdown(
        f"""
        <div class="ub-duel-delta">
          <div style="display:flex;align-items:center;gap:0.65rem;flex-wrap:wrap;">
            {icon_svg("scale", 18, GOLD_SOFT)}
            <span style="font-size:0.86rem;color:{TEXT_PRIMARY};font-weight:600;">Synthèse du duel</span>
            <span class="ub-pill ub-pill-amber ub-pill-mono">LLM seul : 0 citation</span>
            {rag_verdict}
          </div>
          <div style="display:flex;align-items:center;gap:0.5rem;flex-wrap:wrap;">
            <span class="ub-pill ub-pill-slate ub-pill-mono">Δ Latence : {delta_str}</span>
            <span class="ub-pill ub-pill-gold ub-pill-mono">Récupération : {rag_ret_ms:.0f} ms</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns(2, gap="large")
    with col_left:
        body_html = (
            f'<div style="color:#FDA4AF;font-size:0.86rem;">Erreur LLM seul : {esc(llm_err)}</div>'
            if llm_err
            else f'<div class="ub-answer-body">{_format_answer_html(llm_text)}</div>'
        )
        st.markdown(
            f"""
            <div class="ub-duel-card ub-duel-llm">
              <div class="ub-answer-hdr">
                <div style="display:flex;align-items:center;gap:0.45rem;flex-wrap:wrap;">
                  <span class="ub-pill ub-pill-amber">{icon_svg("warning", 12, "#FCD34D")} {esc(llm_model)} seul</span>
                  <span class="ub-pill ub-pill-slate">Sans RAG · Non vérifié</span>
                </div>
                <span class="ub-pill ub-pill-slate ub-pill-mono">{icon_svg("clock", 12, TEXT_MUTED)} {llm_lat:.0f} ms</span>
              </div>
              {body_html}
              <div style="margin-top:0.85rem;padding-top:0.65rem;border-top:1px solid rgba(148,163,184,0.12);font-size:0.76rem;color:{TEXT_DIM};display:flex;align-items:center;gap:0.4rem;">
                {icon_svg("info", 13, AMBER)} Aucun accès au corpus officiel USTHB — risque élevé d'hallucination ou de date obsolète.
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_right:
        st.markdown(
            f"""
            <div style="margin-bottom:0.35rem;display:flex;align-items:center;justify-content:space-between;">
              <span class="ub-pill ub-pill-emerald">{icon_svg("shield", 12, "#6EE7B7")} USTHBrain (RAG contraint)</span>
              <span class="ub-pill ub-pill-slate ub-pill-mono">{rag_ret_ms:.0f} ms ret + {rag_gen_ms:.0f} ms LLM</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        render_rag_response(rag, threshold=threshold, key_prefix="duel_rag", show_export=False)

    if query:
        st.caption(f"Question testée : « {query} »")


# ---------------------------------------------------------------------------
# Document Card & Architecture Pipeline SVG
# ---------------------------------------------------------------------------
def render_doc_card_html(doc: Any) -> str:
    """Return HTML for a sleek corpus document card."""
    doc_id = esc(safe_get(doc, "document_id", "DOC-???"))
    titre = esc(safe_get(doc, "titre", "Sans titre"))
    doc_type = str(safe_get(doc, "type", "information") or "information")
    version = esc(safe_get(doc, "version", "1.0"))
    pub_date = esc(safe_get(doc, "date_publication", "—"))
    char_count = int(safe_get(doc, "char_count", 0) or 0)
    section_count = int(safe_get(doc, "section_count", 0) or 0)
    pill_cls = _doc_type_pill_class(doc_type)
    return f"""
    <div class="ub-doc-card">
      <div style="display:flex;align-items:center;justify-content:space-between;gap:0.4rem;flex-wrap:wrap;">
        <span class="ub-pill ub-pill-gold ub-pill-mono">{doc_id}</span>
        <span class="ub-pill {pill_cls}">{esc(doc_type)}</span>
      </div>
      <div class="ub-doc-title">{titre}</div>
      <div class="ub-doc-meta">
        <span>v{version}</span>
        <span>{pub_date}</span>
        <span>{section_count} sect.</span>
        <span>{char_count:,} car.</span>
      </div>
    </div>
    """


def render_architecture_diagram_svg(
    top_k: int,
    alpha: float,
    threshold: float,
    backend_label: str,
    model_name: str,
) -> str:
    """Return an executive horizontal SVG pipeline diagram of USTHBrain."""
    short_model = esc(model_name.split("/")[-1] if model_name else "Gemma 4 31B")
    backend = esc(backend_label or "TF-IDF + BM25")
    return f"""
    <div class="ub-arch-box">
      <svg viewBox="0 0 980 230" width="100%" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Architecture RAG USTHBrain">
        <defs>
          <linearGradient id="arch-blue" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="#1E3A8A" stop-opacity="0.72"/>
            <stop offset="100%" stop-color="#0F1D34" stop-opacity="0.92"/>
          </linearGradient>
          <linearGradient id="arch-gold" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="#3B2F12" stop-opacity="0.75"/>
            <stop offset="100%" stop-color="#0F1D34" stop-opacity="0.92"/>
          </linearGradient>
          <linearGradient id="arch-green" x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stop-color="#064E3B" stop-opacity="0.65"/>
            <stop offset="100%" stop-color="#0F1D34" stop-opacity="0.92"/>
          </linearGradient>
          <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#38BDF8"/>
          </marker>
          <marker id="arr-gold" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#D4AF37"/>
          </marker>
          <marker id="arr-rose" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
            <path d="M 0 1 L 10 5 L 0 9 z" fill="#F43F5E"/>
          </marker>
        </defs>

        <!-- Arrows -->
        <line x1="145" y1="88" x2="180" y2="88" stroke="#38BDF8" stroke-width="2" marker-end="url(#arr)"/>
        <line x1="340" y1="88" x2="375" y2="88" stroke="#38BDF8" stroke-width="2" marker-end="url(#arr)"/>
        <line x1="535" y1="88" x2="570" y2="88" stroke="#D4AF37" stroke-width="2" marker-end="url(#arr-gold)"/>
        <line x1="720" y1="88" x2="755" y2="88" stroke="#38BDF8" stroke-width="2" marker-end="url(#arr)"/>
        <!-- Refusal branch -->
        <line x1="455" y1="138" x2="455" y2="165" stroke="#F43F5E" stroke-width="2" marker-end="url(#arr-rose)"/>
        <!-- Verifier to final -->
        <path d="M 855 138 L 855 186 L 760 186" fill="none" stroke="#10B981" stroke-width="2" marker-end="url(#arr)"/>

        <!-- Node 1: Corpus & Question -->
        <rect x="12" y="38" width="133" height="100" rx="12" fill="url(#arch-blue)" stroke="#38BDF8" stroke-opacity="0.45" stroke-width="1.4"/>
        <text x="78" y="64" text-anchor="middle" fill="#D4AF37" font-family="JetBrains Mono, monospace" font-size="10" font-weight="600">01 · ENTRÉE</text>
        <text x="78" y="88" text-anchor="middle" fill="#F1F5F9" font-family="Plus Jakarta Sans, sans-serif" font-size="13" font-weight="700">Question FR</text>
        <text x="78" y="108" text-anchor="middle" fill="#94A3B8" font-family="JetBrains Mono, monospace" font-size="9.5">Normalisation</text>
        <text x="78" y="122" text-anchor="middle" fill="#94A3B8" font-family="JetBrains Mono, monospace" font-size="9.5">+ 10 Docs MD</text>

        <!-- Node 2: Hybrid Retriever -->
        <rect x="182" y="38" width="158" height="100" rx="12" fill="url(#arch-blue)" stroke="#2563EB" stroke-opacity="0.65" stroke-width="1.4"/>
        <text x="261" y="64" text-anchor="middle" fill="#7DD3FC" font-family="JetBrains Mono, monospace" font-size="10" font-weight="600">02 · RETRIEVAL</text>
        <text x="261" y="88" text-anchor="middle" fill="#F1F5F9" font-family="Plus Jakarta Sans, sans-serif" font-size="13" font-weight="700">Hybride + RRF</text>
        <text x="261" y="108" text-anchor="middle" fill="#CBD5E1" font-family="JetBrains Mono, monospace" font-size="9.5">{backend}</text>
        <text x="261" y="123" text-anchor="middle" fill="#94A3B8" font-family="JetBrains Mono, monospace" font-size="9.5">Top-{top_k} · α = {alpha:.2f}</text>

        <!-- Node 3: Refusal Gate -->
        <rect x="377" y="38" width="158" height="100" rx="12" fill="url(#arch-gold)" stroke="#D4AF37" stroke-opacity="0.65" stroke-width="1.4"/>
        <text x="456" y="64" text-anchor="middle" fill="#E7C96B" font-family="JetBrains Mono, monospace" font-size="10" font-weight="600">03 · GARDE-FOU</text>
        <text x="456" y="88" text-anchor="middle" fill="#F1F5F9" font-family="Plus Jakarta Sans, sans-serif" font-size="13" font-weight="700">Seuil de refus</text>
        <text x="456" y="108" text-anchor="middle" fill="#CBD5E1" font-family="JetBrains Mono, monospace" font-size="9.5">score ≥ τ ({threshold:.2f})</text>
        <text x="456" y="123" text-anchor="middle" fill="#94A3B8" font-family="JetBrains Mono, monospace" font-size="9.5">Anti-hors-sujet</text>

        <!-- Node 4: LLM Gemma 4 -->
        <rect x="572" y="38" width="148" height="100" rx="12" fill="url(#arch-blue)" stroke="#38BDF8" stroke-opacity="0.55" stroke-width="1.4"/>
        <text x="646" y="64" text-anchor="middle" fill="#7DD3FC" font-family="JetBrains Mono, monospace" font-size="10" font-weight="600">04 · GÉNÉRATION</text>
        <text x="646" y="88" text-anchor="middle" fill="#F1F5F9" font-family="Plus Jakarta Sans, sans-serif" font-size="13" font-weight="700">{short_model}</text>
        <text x="646" y="108" text-anchor="middle" fill="#CBD5E1" font-family="JetBrains Mono, monospace" font-size="9.5">Prompt strict JSON</text>
        <text x="646" y="123" text-anchor="middle" fill="#94A3B8" font-family="JetBrains Mono, monospace" font-size="9.5">Priorité mises à jour</text>

        <!-- Node 5: Citation Verifier -->
        <rect x="757" y="38" width="208" height="100" rx="12" fill="url(#arch-green)" stroke="#10B981" stroke-opacity="0.65" stroke-width="1.4"/>
        <text x="861" y="64" text-anchor="middle" fill="#6EE7B7" font-family="JetBrains Mono, monospace" font-size="10" font-weight="600">05 · VÉRIFICATION</text>
        <text x="861" y="88" text-anchor="middle" fill="#F1F5F9" font-family="Plus Jakarta Sans, sans-serif" font-size="13" font-weight="700">Audit des citations</text>
        <text x="861" y="108" text-anchor="middle" fill="#CBD5E1" font-family="JetBrains Mono, monospace" font-size="9.5">Contrôle DOC-XXX &amp; quote</text>
        <text x="861" y="123" text-anchor="middle" fill="#94A3B8" font-family="JetBrains Mono, monospace" font-size="9.5">Rejet IDs hallucinés</text>

        <!-- Refusal box -->
        <rect x="358" y="168" width="196" height="44" rx="9" fill="rgba(244,63,94,0.14)" stroke="#F43F5E" stroke-opacity="0.6" stroke-width="1.2"/>
        <text x="456" y="187" text-anchor="middle" fill="#FECDD3" font-family="Plus Jakarta Sans, sans-serif" font-size="11" font-weight="700">Refus sécurisé (pré-LLM)</text>
        <text x="456" y="202" text-anchor="middle" fill="#94A3B8" font-family="JetBrains Mono, monospace" font-size="9">« Info non disponible »</text>

        <!-- Verified output box -->
        <rect x="595" y="168" width="162" height="44" rx="9" fill="rgba(16,185,129,0.14)" stroke="#10B981" stroke-opacity="0.6" stroke-width="1.2"/>
        <text x="676" y="187" text-anchor="middle" fill="#A7F3D0" font-family="Plus Jakarta Sans, sans-serif" font-size="11" font-weight="700">Réponse certifiée</text>
        <text x="676" y="202" text-anchor="middle" fill="#94A3B8" font-family="JetBrains Mono, monospace" font-size="9">Sources + Extraits exacts</text>
      </svg>
    </div>
    """


# ---------------------------------------------------------------------------
# Markdown Exporters
# ---------------------------------------------------------------------------
def format_answer_export_markdown(resp: Any) -> str:
    """Format a single RAGResponse into clean downloadable Markdown."""
    query = str(safe_get(resp, "query", "") or "")
    answer = str(safe_get(resp, "answer", "") or "")
    status = str(safe_get(resp, "status", "") or "")
    model = str(safe_get(resp, "model", "") or "")
    latency = float(safe_get(resp, "latency_ms", 0.0) or 0.0)
    citations = list(safe_get(resp, "citations", []) or [])

    lines = [
        "# USTHBrain — Réponse vérifiée",
        "",
        f"**Question :** {query}",
        f"**Statut :** `{status}` | **Modèle :** `{model}` | **Latence :** `{latency:.0f} ms`",
        "",
        "## Réponse",
        "",
        answer,
        "",
    ]
    if citations:
        lines.extend(["## Sources citées", ""])
        for c in citations:
            doc_id = safe_get(c, "document_id", "")
            titre = safe_get(c, "titre", "")
            sec = safe_get(c, "section", "")
            ver = safe_get(c, "version", "")
            quote = safe_get(c, "exact_quote", "")
            url = safe_get(c, "source_url", "")
            lines.append(f"- **{doc_id}** — {titre} (§ {sec}, v{ver})")
            if quote:
                lines.append(f'  > « {quote} »')
            if url:
                lines.append(f"  - Lien : {url}")
        lines.append("")
    lines.append("*Généré par USTHBrain — USTHB · M2 RCR*")
    return "\n".join(lines)


def format_conversation_export_markdown(messages: Sequence[Dict[str, Any]]) -> str:
    """Export the full conversation history as clean Markdown."""
    lines = ["# USTHBrain — Transcription de session", ""]
    for idx, msg in enumerate(messages, start=1):
        role = msg.get("role")
        if role == "user":
            lines.extend([f"## Question {idx // 2 + 1}", "", str(msg.get("content", "")), ""])
        elif role == "assistant" and msg.get("response") is not None:
            resp = msg["response"]
            lines.extend([
                "### Réponse USTHBrain",
                "",
                str(safe_get(resp, "answer", "") or ""),
                "",
            ])
            cites = list(safe_get(resp, "citations", []) or [])
            if cites:
                lines.append("**Sources :** " + ", ".join(
                    f"`{safe_get(c, 'document_id', '')}` (§ {safe_get(c, 'section', '')})"
                    for c in cites
                ))
                lines.append("")
            lines.extend(["---", ""])
    lines.append("*Exporté depuis USTHBrain — Assistant Documentaire USTHB · M2 RCR*")
    return "\n".join(lines)
