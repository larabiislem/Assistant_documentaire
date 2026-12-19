"""USTHBrain — Chatbot moderne adapté au logo et à la charte USTHB (M2 RCR)."""
from __future__ import annotations

import base64
import html
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

import streamlit as st

from src.config import BASE_DIR, UNIVERSITY_NAME, get_settings
from src.llm_client import GemmaClient
from src.loader import DocumentMeta, TestQuestion, load_corpus, load_test_questions
from src.rag_pipeline import LLMOnlyResponse, RAGPipeline, RAGResponse
from src.retriever import HybridRetriever

# ---------------------------------------------------------------------------
# Brand Assets
# ---------------------------------------------------------------------------
LOGO_PATH: Path = BASE_DIR / "assets" / "usthbrain_logo.jpg"

st.set_page_config(
    page_title="USTHBrain — Votre assistant IA de l'USTHB",
    page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "🎓",
    layout="centered",
    initial_sidebar_state="collapsed",
)


@st.cache_data(show_spinner=False)
def _load_logo_data_uri() -> str:
    """Charge le logo officiel USTHBrain en data URI base64 (mis en cache)."""
    if not LOGO_PATH.exists():
        return ""
    encoded = base64.b64encode(LOGO_PATH.read_bytes()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def logo_img_html(size: int, css_class: str = "ub-logo-img") -> str:
    """Retourne la balise <img> HTML du logo USTHBrain à la taille voulue."""
    uri = _load_logo_data_uri()
    if not uri:
        return (
            f'<div class="{css_class}" style="width:{size}px;height:{size}px;'
            f'display:flex;align-items:center;justify-content:center;'
            f'background:#0B2559;color:#4ED4FF;font-weight:700;border-radius:18px;">U</div>'
        )
    return (
        f'<img src="{uri}" alt="USTHBrain" class="{css_class}" '
        f'width="{size}" height="{size}" />'
    )


# ---------------------------------------------------------------------------
# Design System — Charte officielle USTHBrain (Navy / Royal Blue / Cyan / Gold)
# ---------------------------------------------------------------------------
BRAND_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
  --bg: #F4F7FC;
  --surface: #FFFFFF;
  --surface-soft: #F8FAFE;
  --border: #E2EAF4;
  --border-strong: #CBD8EA;

  /* Palette extraite du logo USTHBrain */
  --navy: #0B2559;
  --navy-soft: #1B3B78;
  --royal: #1356B8;
  --royal-hover: #0F479C;
  --cyan: #3EC6FF;
  --cyan-deep: #0E8FD1;
  --cyan-soft: #ECF9FF;
  --cyan-border: #BEE8FB;
  --gold: #E8A817;
  --gold-bg: #FFFBF0;
  --gold-text: #8F6408;

  /* Textes & statuts */
  --ink: #0F2347;
  --ink-soft: #3B4E6E;
  --muted: #647794;
  --dim: #8D9FB8;
  --sage-bg: #ECFDF5;
  --sage-border: #BBEFD5;
  --sage-text: #0C7A5F;
  --rose-bg: #FFF1F3;
  --rose-border: #FFD4DB;
  --rose-text: #BE123C;
  --amber-bg: #FFF9EB;
  --amber-border: #FDE29A;
  --amber-text: #92580A;

  --shadow-xs: 0 1px 3px rgba(11, 37, 89, 0.05);
  --shadow-sm: 0 4px 16px rgba(11, 37, 89, 0.06);
  --shadow-logo: 0 12px 30px rgba(19, 86, 184, 0.16), 0 0 0 4px rgba(62, 198, 255, 0.16);
  --shadow-float: 0 10px 30px rgba(11, 37, 89, 0.10), 0 2px 8px rgba(19, 86, 184, 0.06);
  --font-ui: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  --font-mono: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace;
}

@keyframes ubFadeUp {
  from { opacity: 0; transform: translateY(8px); }
  to   { opacity: 1; transform: translateY(0); }
}

/* Force light color-scheme everywhere */
:root, html, body, .stApp {
  color-scheme: light !important;
}
html, body, .stApp {
  background:
    radial-gradient(960px 440px at 10% -10%, rgba(62, 198, 255, 0.12), transparent 60%),
    radial-gradient(760px 380px at 92% -6%, rgba(19, 86, 184, 0.09), transparent 58%),
    radial-gradient(500px 260px at 50% 0%, rgba(232, 168, 23, 0.05), transparent 60%),
    var(--bg) !important;
  color: var(--ink) !important;
  font-family: var(--font-ui) !important;
}

/* Hide Streamlit chrome clutter */
#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {
  visibility: hidden;
  height: 0;
}
header[data-testid="stHeader"] {
  background: transparent !important;
}

/* Reading column */
.main .block-container {
  max-width: 800px;
  padding-top: 1.5rem;
  padding-bottom: 7.5rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
  background: var(--surface) !important;
  border-right: 1px solid var(--border);
}
section[data-testid="stSidebar"] hr {
  border-color: var(--border);
  margin: 0.9rem 0;
}
[data-testid="collapsedControl"], [data-testid="stSidebarCollapseButton"] {
  color: var(--navy) !important;
}

/* Logo styles */
.ub-logo-header {
  width: 78px;
  height: 78px;
  border-radius: 20px;
  object-fit: cover;
  background: #FFFFFF;
  border: 2px solid rgba(19, 86, 184, 0.14);
  box-shadow: 0 8px 22px rgba(11, 37, 89, 0.13);
  flex-shrink: 0;
}
.ub-logo-hero {
  width: 172px;
  height: 172px;
  border-radius: 36px;
  object-fit: cover;
  background: #FFFFFF;
  border: 3px solid #FFFFFF;
  box-shadow: var(--shadow-logo);
  display: block;
  margin: 0 auto 0.95rem auto;
}
.ub-logo-avatar {
  width: 44px;
  height: 44px;
  border-radius: 50%;
  object-fit: cover;
  background: #FFFFFF;
  border: 2px solid var(--cyan-border);
  box-shadow: 0 3px 10px rgba(19, 86, 184, 0.14);
  display: block;
}
.ub-logo-sidebar {
  width: 56px;
  height: 56px;
  border-radius: 14px;
  object-fit: cover;
  background: #FFFFFF;
  border: 1.5px solid var(--border);
  box-shadow: var(--shadow-xs);
  flex-shrink: 0;
}

/* Header */
.ub-header {
  display: flex;
  align-items: center;
  gap: 16px;
  padding: 0.15rem 0 1.05rem 0;
  margin-bottom: 1.05rem;
  border-bottom: 1.5px solid var(--border);
}
.ub-title {
  font-size: 1.72rem;
  font-weight: 800;
  letter-spacing: -0.03em;
  color: var(--navy);
  line-height: 1.08;
}
.ub-title span {
  color: var(--cyan-deep);
  font-style: italic;
  font-weight: 700;
}
.ub-subtitle {
  font-size: 0.86rem;
  color: var(--muted);
  margin-top: 4px;
  font-weight: 500;
}
.ub-status {
  margin-left: auto;
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 6px 13px;
  border-radius: 999px;
  background: var(--sage-bg);
  border: 1px solid var(--sage-border);
  color: var(--sage-text);
  font-size: 0.75rem;
  font-weight: 600;
  white-space: nowrap;
}
.ub-status::before {
  content: "";
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #10B981;
  box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.18);
}
.ub-status-off {
  background: var(--rose-bg);
  border-color: var(--rose-border);
  color: var(--rose-text);
}
.ub-status-off::before {
  background: #E11D48;
  box-shadow: 0 0 0 3px rgba(225, 29, 72, 0.16);
}

/* Test-question selector card */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 18px !important;
  padding: 0.75rem 0.95rem 0.85rem 0.95rem !important;
  box-shadow: var(--shadow-sm) !important;
  margin-bottom: 1.05rem;
}
.ub-card-eyebrow {
  font-size: 0.71rem;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--royal);
  margin-bottom: 0.25rem;
}

/* Selectbox (clean light palette) */
[data-testid="stSelectbox"] label {
  display: none !important;
}
[data-testid="stSelectbox"] > div > div,
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
  background: var(--surface-soft) !important;
  border: 1px solid var(--border-strong) !important;
  border-radius: 12px !important;
  color: var(--ink) !important;
  font-family: var(--font-ui) !important;
  font-size: 0.87rem !important;
  min-height: 42px;
  box-shadow: none !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] * {
  color: var(--ink) !important;
}
[data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within {
  border-color: var(--royal) !important;
  box-shadow: 0 0 0 3px rgba(62, 198, 255, 0.22) !important;
}
div[data-baseweb="popover"] ul,
div[data-baseweb="popover"] [role="listbox"] {
  background: var(--surface) !important;
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
  box-shadow: var(--shadow-float) !important;
}
div[data-baseweb="popover"] li {
  background: var(--surface) !important;
  color: var(--ink) !important;
  font-family: var(--font-ui) !important;
  font-size: 0.85rem !important;
}
div[data-baseweb="popover"] li:hover,
div[data-baseweb="popover"] li[aria-selected="true"] {
  background: var(--cyan-soft) !important;
  color: var(--navy) !important;
}

/* Primary button ("Tester") */
button[kind="primary"], [data-testid="baseButton-primary"] {
  background: linear-gradient(135deg, var(--navy) 0%, var(--royal) 100%) !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: 12px !important;
  min-height: 42px !important;
  font-family: var(--font-ui) !important;
  font-size: 0.87rem !important;
  font-weight: 600 !important;
  box-shadow: 0 4px 12px rgba(19, 86, 184, 0.26) !important;
  transition: all 0.16s ease !important;
}
button[kind="primary"]:hover:not(:disabled), [data-testid="baseButton-primary"]:hover:not(:disabled) {
  background: linear-gradient(135deg, var(--royal) 0%, var(--cyan-deep) 100%) !important;
  transform: translateY(-1px);
}
button[kind="primary"]:disabled, [data-testid="baseButton-primary"]:disabled {
  background: #E4ECF5 !important;
  color: #93A5BD !important;
  box-shadow: none !important;
}

/* Suggestion cards */
button[kind="secondary"], [data-testid="baseButton-secondary"] {
  background: var(--surface) !important;
  color: var(--ink) !important;
  border: 1px solid var(--border) !important;
  border-radius: 16px !important;
  padding: 0.85rem 1rem !important;
  font-family: var(--font-ui) !important;
  font-size: 0.85rem !important;
  line-height: 1.48 !important;
  text-align: left !important;
  box-shadow: var(--shadow-xs) !important;
  min-height: 78px;
  transition: all 0.18s ease !important;
  align-items: flex-start !important;
  justify-content: flex-start !important;
}
button[kind="secondary"]:hover, [data-testid="baseButton-secondary"]:hover {
  border-color: var(--cyan) !important;
  background: #FFFFFF !important;
  box-shadow: 0 8px 20px rgba(19, 86, 184, 0.10) !important;
  transform: translateY(-2px);
}
button[kind="secondary"] p, [data-testid="baseButton-secondary"] p {
  text-align: left !important;
  margin: 0 !important;
  color: var(--ink-soft) !important;
}
button[kind="secondary"] strong, [data-testid="baseButton-secondary"] strong {
  color: var(--royal) !important;
  font-size: 0.78rem !important;
  letter-spacing: 0.01em;
}

/* Welcome Hero with large mascot logo */
.ub-welcome {
  text-align: center;
  padding: 1.15rem 1rem 1.2rem 1rem;
  animation: ubFadeUp 0.35s ease;
}
.ub-welcome-badge {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 13px;
  border-radius: 999px;
  background: var(--gold-bg);
  border: 1px solid rgba(232, 168, 23, 0.42);
  color: var(--gold-text);
  font-size: 0.73rem;
  font-weight: 700;
  margin-bottom: 0.65rem;
}
.ub-welcome h2 {
  font-size: 1.54rem;
  font-weight: 800;
  color: var(--navy);
  margin: 0 0 0.4rem 0;
  letter-spacing: -0.025em;
}
.ub-welcome p {
  font-size: 0.92rem;
  color: var(--muted);
  max-width: 510px;
  margin: 0 auto;
  line-height: 1.6;
}
.ub-sug-heading {
  font-size: 0.72rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: var(--dim);
  margin: 0.45rem 0 0.5rem 0.2rem;
}

/* Social-Messenger Chat Bubbles */
.ub-msg-row {
  display: flex;
  width: 100%;
  margin: 0.7rem 0 0.25rem 0;
  animation: ubFadeUp 0.28s ease;
}
.ub-msg-row.user {
  justify-content: flex-end;
}
.ub-msg-row.assistant {
  justify-content: flex-start;
  align-items: flex-end;
  gap: 11px;
}
.ub-avatar-wrap {
  flex-shrink: 0;
  margin-bottom: 18px;
}
.ub-bubble-col {
  display: flex;
  flex-direction: column;
  max-width: 78%;
}
.ub-msg-row.user .ub-bubble-col {
  align-items: flex-end;
}
.ub-msg-row.assistant .ub-bubble-col {
  align-items: flex-start;
  max-width: 82%;
}
.ub-bubble {
  padding: 0.85rem 1.12rem;
  font-size: 0.94rem;
  line-height: 1.58;
  word-wrap: break-word;
}
.ub-bubble.user {
  background: linear-gradient(135deg, var(--navy) 0%, var(--royal) 65%, #1E73D8 100%);
  color: #FFFFFF;
  border-radius: 20px 20px 6px 20px;
  box-shadow: 0 6px 18px rgba(11, 37, 89, 0.20);
}
.ub-bubble.assistant {
  background: var(--surface);
  color: var(--ink);
  border: 1px solid var(--border);
  border-radius: 20px 20px 20px 6px;
  box-shadow: var(--shadow-sm);
}
.ub-bubble.error {
  background: var(--rose-bg);
  color: var(--rose-text);
  border: 1px solid var(--rose-border);
  border-radius: 20px 20px 20px 6px;
}
.ub-meta-line {
  font-size: 0.70rem;
  color: var(--dim);
  margin: 4px 8px 0 8px;
  font-weight: 500;
}
.ub-bubble-sources {
  display: flex;
  flex-wrap: wrap;
  gap: 5px;
  margin-top: 0.68rem;
  padding-top: 0.6rem;
  border-top: 1px solid #EDF2F8;
}
.ub-source-pill {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 3px 10px;
  border-radius: 999px;
  background: var(--cyan-soft);
  border: 1px solid var(--cyan-border);
  color: var(--navy);
  font-family: var(--font-mono);
  font-size: 0.70rem;
  font-weight: 500;
}
.ub-refusal-pill {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 11px;
  border-radius: 999px;
  background: var(--rose-bg);
  border: 1px solid var(--rose-border);
  color: var(--rose-text);
  font-size: 0.73rem;
  font-weight: 600;
  margin-top: 0.55rem;
}

/* Expander — force clean light white in ALL states */
[data-testid="stExpander"],
[data-testid="stExpander"] details,
[data-testid="stExpander"] details[open],
[data-testid="stExpander"] summary,
[data-testid="stExpander"] details > summary,
[data-testid="stExpander"] details[open] > summary,
[data-testid="stExpander"] summary:hover,
[data-testid="stExpander"] summary:focus,
[data-testid="stExpander"] summary:active,
[data-testid="stExpander"] summary:focus-visible,
[data-testid="stExpanderDetails"] {
  background: #FFFFFF !important;
  background-color: #FFFFFF !important;
  color: var(--ink-soft) !important;
}
[data-testid="stExpander"] {
  border: 1px solid var(--border) !important;
  border-radius: 14px !important;
  margin-top: 0.35rem !important;
  box-shadow: var(--shadow-xs) !important;
  overflow: hidden !important;
}
[data-testid="stExpander"] summary {
  font-family: var(--font-ui) !important;
  font-size: 0.82rem !important;
  font-weight: 600 !important;
  padding: 0.55rem 0.85rem !important;
  transition: background-color 0.15s ease, color 0.15s ease !important;
}
[data-testid="stExpander"] summary:hover {
  background: var(--cyan-soft) !important;
  background-color: var(--cyan-soft) !important;
  color: var(--navy) !important;
}
[data-testid="stExpander"] details[open] > summary {
  background: var(--surface-soft) !important;
  background-color: var(--surface-soft) !important;
  border-bottom: 1px solid #EDF2F8 !important;
  color: var(--navy) !important;
}
[data-testid="stExpander"] summary p,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary div {
  color: inherit !important;
  background: transparent !important;
}
[data-testid="stExpander"] svg,
[data-testid="stExpanderIcon"] {
  fill: var(--royal) !important;
  stroke: none !important;
  color: var(--royal) !important;
}
[data-testid="stExpanderDetails"] {
  padding: 0.6rem 0.85rem 0.7rem 0.85rem !important;
}

/* Verbatim excerpt card with tassel-gold border */
.ub-quote {
  margin: 0.4rem 0;
  padding: 0.68rem 0.9rem;
  border-left: 3.5px solid var(--gold);
  background: var(--gold-bg);
  border-radius: 0 10px 10px 0;
  font-size: 0.84rem;
  color: var(--ink-soft);
  line-height: 1.54;
}
.ub-quote-meta {
  font-family: var(--font-mono);
  font-size: 0.70rem;
  font-weight: 600;
  color: var(--gold-text);
  margin-bottom: 3px;
}

/* Optional LLM comparison bubble */
.ub-compare-card {
  margin: 0.35rem 0 0.35rem 55px;
  max-width: 82%;
  padding: 0.75rem 1rem;
  border-radius: 16px 16px 16px 6px;
  background: var(--amber-bg);
  border: 1px solid var(--amber-border);
  font-size: 0.87rem;
  color: #451A03;
  line-height: 1.55;
}
.ub-compare-label {
  font-size: 0.70rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--amber-text);
  margin-bottom: 4px;
}

/* Fixed Bottom Composer — Clean White Pill */
[data-testid="stBottom"],
[data-testid="stBottom"] > div,
[data-testid="stBottomBlockContainer"] {
  background: linear-gradient(180deg, rgba(244, 247, 252, 0) 0%, #F4F7FC 36%) !important;
  border: none !important;
  box-shadow: none !important;
}
[data-testid="stBottomBlockContainer"] {
  max-width: 800px !important;
  padding-top: 0.85rem !important;
  padding-bottom: 1.15rem !important;
}
[data-testid="stChatInput"] {
  background: #FFFFFF !important;
  background-color: #FFFFFF !important;
  border: 1.5px solid #CFE0F5 !important;
  border-radius: 999px !important;
  box-shadow: var(--shadow-float) !important;
  padding: 0.25rem 0.35rem 0.25rem 0.9rem !important;
  transition: border-color 0.18s ease, box-shadow 0.18s ease !important;
}
[data-testid="stChatInput"]:focus-within {
  border-color: var(--royal) !important;
  box-shadow: 0 10px 30px rgba(19, 86, 184, 0.15), 0 0 0 3px rgba(62, 198, 255, 0.22) !important;
}
[data-testid="stChatInput"] > div,
[data-testid="stChatInput"] > div > div,
[data-testid="stChatInput"] [data-baseweb="base-input"],
[data-testid="stChatInput"] [data-baseweb="textarea"] {
  background: #FFFFFF !important;
  background-color: #FFFFFF !important;
  border: none !important;
  box-shadow: none !important;
  color: var(--ink) !important;
}
[data-testid="stChatInputTextArea"],
[data-testid="stChatInput"] textarea {
  background: #FFFFFF !important;
  background-color: #FFFFFF !important;
  color: var(--ink) !important;
  caret-color: var(--royal) !important;
  font-family: var(--font-ui) !important;
  font-size: 0.94rem !important;
  line-height: 1.45 !important;
  padding: 0.55rem 0.5rem !important;
}
[data-testid="stChatInputTextArea"]::placeholder,
[data-testid="stChatInput"] textarea::placeholder {
  color: #8496B0 !important;
  opacity: 1 !important;
}
[data-testid="stChatInputSubmitButton"] {
  background: linear-gradient(135deg, var(--navy) 0%, var(--royal) 100%) !important;
  color: #FFFFFF !important;
  border: none !important;
  border-radius: 50% !important;
  width: 38px !important;
  height: 38px !important;
  min-width: 38px !important;
  max-width: 38px !important;
  flex: 0 0 38px !important;
  padding: 0 !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  box-shadow: 0 3px 10px rgba(19, 86, 184, 0.28) !important;
  transition: transform 0.14s ease, box-shadow 0.14s ease !important;
}
[data-testid="stChatInputSubmitButton"]:hover:not(:disabled) {
  background: linear-gradient(135deg, var(--royal) 0%, var(--cyan-deep) 100%) !important;
  transform: scale(1.05);
}
[data-testid="stChatInputSubmitButton"] svg {
  fill: #FFFFFF !important;
  color: #FFFFFF !important;
  width: 18px !important;
  height: 18px !important;
}
[data-testid="stChatInputSubmitButton"]:disabled {
  background: #E4ECF5 !important;
  box-shadow: none !important;
}
[data-testid="stChatInputSubmitButton"]:disabled svg {
  fill: #93A5BD !important;
  color: #93A5BD !important;
}

/* Sidebar doc rows & meta */
.ub-doc-item {
  display: flex;
  align-items: baseline;
  gap: 7px;
  padding: 0.44rem 0.6rem;
  margin-bottom: 0.3rem;
  border-radius: 10px;
  background: var(--surface-soft);
  border: 1px solid var(--border);
  font-size: 0.79rem;
  color: var(--ink-soft);
}
.ub-doc-id {
  font-family: var(--font-mono);
  color: var(--royal);
  font-size: 0.71rem;
  font-weight: 600;
  white-space: nowrap;
}
.ub-side-meta {
  font-size: 0.76rem;
  color: var(--muted);
  background: var(--surface-soft);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 0.6rem 0.75rem;
  margin-top: 0.7rem;
  line-height: 1.5;
}
.ub-side-meta code {
  font-family: var(--font-mono);
  font-size: 0.71rem;
  color: var(--navy);
  background: var(--cyan-soft);
  padding: 1px 5px;
  border-radius: 5px;
}
section[data-testid="stSidebar"] button[kind="secondary"] {
  min-height: 40px !important;
  padding: 0.5rem 0.85rem !important;
  text-align: center !important;
  justify-content: center !important;
  align-items: center !important;
  border-radius: 12px !important;
  background: var(--cyan-soft) !important;
  border-color: var(--cyan-border) !important;
  color: var(--navy) !important;
  font-weight: 600 !important;
}
section[data-testid="stSidebar"] button[kind="secondary"] p {
  text-align: center !important;
  color: var(--navy) !important;
}
</style>
"""

SUGGESTIONS: List[Tuple[str, str]] = [
    ("Inscriptions", "Puis-je m'inscrire après le 15 septembre ?"),
    ("Bibliothèque · 3 oct.", "La bibliothèque est-elle ouverte le samedi 3 octobre 2026 ?"),
    ("Bourse sociale", "Un étudiant ayant une moyenne de 11 peut-il obtenir la bourse sociale ?"),
    ("Hors sujet", "Quelle est la politique de l'université concernant les fusées étudiantes ?"),
]


# ---------------------------------------------------------------------------
# Cached Backend Resources
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def init_backend() -> Tuple[List[DocumentMeta], List[TestQuestion], RAGPipeline, GemmaClient]:
    settings = get_settings()
    docs, chunks = load_corpus(settings.corpus_dir)
    test_questions = load_test_questions(settings.corpus_dir)
    retriever = HybridRetriever(chunks, index_dir=settings.index_dir)
    retriever.build_index(force=False)
    llm_client = GemmaClient(
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url,
        model=settings.llm_model_name,
        timeout=settings.llm_timeout_seconds,
    )
    pipeline = RAGPipeline(
        retriever=retriever,
        llm_client=llm_client,
        refusal_threshold=settings.refusal_threshold,
        top_k=settings.top_k,
        hybrid_alpha=settings.hybrid_alpha,
    )
    return docs, test_questions, pipeline, llm_client


# ---------------------------------------------------------------------------
# Social-Messenger Message Renderers
# ---------------------------------------------------------------------------
def _now_label() -> str:
    return datetime.now().strftime("%H:%M")


def _safe_html_text(text: str) -> str:
    return html.escape(text).replace("\n", "<br/>")


def _queue_prompt(prompt: str, expected: Optional[TestQuestion] = None) -> None:
    """Callback on_click fiable : garantit l'envoi dès le 1er clic."""
    st.session_state._queued_prompt = prompt
    st.session_state._queued_expected = expected


def render_user_bubble(text: str, timestamp: str = "") -> None:
    meta = f"Vous · {timestamp}" if timestamp else "Vous"
    st.markdown(
        f'<div class="ub-msg-row user">'
        f'<div class="ub-bubble-col">'
        f'<div class="ub-bubble user">{_safe_html_text(text)}</div>'
        f'<div class="ub-meta-line">{html.escape(meta)}</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_assistant_bubble(
    rag_resp: RAGResponse,
    llm_resp: Optional[LLMOnlyResponse] = None,
    expected: Optional[TestQuestion] = None,
    timestamp: str = "",
) -> None:
    avatar = f'<div class="ub-avatar-wrap">{logo_img_html(44, "ub-logo-avatar")}</div>'

    if rag_resp.status == "error":
        st.markdown(
            f'<div class="ub-msg-row assistant">'
            f'{avatar}'
            f'<div class="ub-bubble-col">'
            f'<div class="ub-bubble error">{_safe_html_text(rag_resp.answer)}</div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        return

    footer_html = ""
    if rag_resp.is_refusal:
        footer_html = '<div class="ub-refusal-pill">Hors corpus · Information non disponible</div>'
    elif rag_resp.citations:
        pills = "".join(
            f'<span class="ub-source-pill">{html.escape(c.document_id)} · {html.escape(c.section)}</span>'
            for c in rag_resp.citations
        )
        footer_html = f'<div class="ub-bubble-sources">{pills}</div>'

    meta_parts = ["USTHBrain"]
    if timestamp:
        meta_parts.append(timestamp)
    if rag_resp.latency_ms:
        meta_parts.append(f"{rag_resp.latency_ms / 1000.0:.1f}s")
    meta_str = " · ".join(meta_parts)

    st.markdown(
        f'<div class="ub-msg-row assistant">'
        f'{avatar}'
        f'<div class="ub-bubble-col">'
        f'<div class="ub-bubble assistant">{_safe_html_text(rag_resp.answer)}{footer_html}</div>'
        f'<div class="ub-meta-line">{html.escape(meta_str)}</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if llm_resp is not None:
        st.markdown(
            '<div class="ub-compare-card">'
            '<div class="ub-compare-label">Comparaison · Gemma 4 31B seul (sans documents)</div>'
            f'{_safe_html_text(llm_resp.text)}'
            '</div>',
            unsafe_allow_html=True,
        )

    if (rag_resp.citations and not rag_resp.is_refusal) or expected is not None:
        _, col_extras = st.columns([0.085, 0.915])
        with col_extras:
            if rag_resp.citations and not rag_resp.is_refusal:
                with st.expander(f"Extraits officiels vérifiés ({len(rag_resp.citations)})"):
                    for c in rag_resp.citations:
                        meta = html.escape(
                            f"{c.document_id} — {c.titre} · § {c.section} (v{c.version})"
                        )
                        st.markdown(
                            f'<div class="ub-quote">'
                            f'<div class="ub-quote-meta">{meta}</div>'
                            f'« {html.escape(c.exact_quote)} »'
                            f'</div>',
                            unsafe_allow_html=True,
                        )
            if expected is not None:
                src_label = expected.source_attendue or "Aucune (hors sujet)"
                with st.expander(f"Réponse attendue · {expected.question_id} ({expected.type})"):
                    st.markdown(f"**Attendu :** {expected.reponse_attendue}")
                    st.caption(f"Source attendue : `{src_label}`")


def handle_query(
    prompt: str,
    pipeline: RAGPipeline,
    compare_mode: bool,
    expected: Optional[TestQuestion] = None,
) -> None:
    """Append user bubble, run RAG, render assistant bubble, and save to state."""
    ts_user = _now_label()
    st.session_state.messages.append({"role": "user", "content": prompt, "ts": ts_user})
    render_user_bubble(prompt, ts_user)

    with st.spinner("USTHBrain consulte les documents officiels…"):
        rag_resp = pipeline.answer(prompt)
        llm_resp = pipeline.answer_llm_only(prompt) if compare_mode else None
    ts_bot = _now_label()
    render_assistant_bubble(rag_resp, llm_resp, expected=expected, timestamp=ts_bot)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "rag_resp": rag_resp,
            "llm_resp": llm_resp,
            "expected": expected,
            "ts": ts_bot,
        }
    )


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------
def main() -> None:
    st.markdown(BRAND_CSS, unsafe_allow_html=True)

    docs, test_questions, pipeline, llm_client = init_backend()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "_queued_prompt" not in st.session_state:
        st.session_state._queued_prompt = None
    if "_queued_expected" not in st.session_state:
        st.session_state._queued_expected = None

    # Minimal branded sidebar
    with st.sidebar:
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:12px;margin:0.15rem 0 1.1rem 0;">'
            f'{logo_img_html(56, "ub-logo-sidebar")}'
            f'<div>'
            f'<div style="font-weight:800;font-size:1.12rem;color:#0B2559;letter-spacing:-0.02em;">'
            f'USTH<span style="color:#0E8FD1;font-style:italic;font-weight:700;">Brain</span></div>'
            f'<div style="font-size:0.74rem;color:#647794;">{UNIVERSITY_NAME} · M2 RCR</div>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
        if st.button("＋ Nouvelle conversation", use_container_width=True, key="new_chat"):
            st.session_state.messages = []
            st.rerun()

        st.markdown("---")
        compare_mode = st.toggle(
            "Comparer avec Gemma 4 seul",
            value=False,
            help="Affiche aussi la réponse du LLM sans documents pour illustrer l'apport du RAG.",
        )

        st.markdown("---")
        with st.expander(f"Corpus officiel ({len(docs)} documents)", expanded=False):
            for d in docs:
                st.markdown(
                    f'<div class="ub-doc-item">'
                    f'<span class="ub-doc-id">{html.escape(d.document_id)}</span>'
                    f'<span>{html.escape(d.titre)}</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        model_label = llm_client.model or "google/gemma-4-31B"
        st.markdown(
            f'<div class="ub-side-meta">'
            f'<b>Modèle actif</b><br/><code>{html.escape(model_label)}</code>'
            f'<br/><span style="color:#8D9FB8;">RAG hybride · {len(docs)} documents</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    # Prominent branded header
    is_online = llm_client.is_configured()
    status_cls = "ub-status" if is_online else "ub-status ub-status-off"
    status_txt = "Gemma 4 31B connecté" if is_online else "API non configurée"
    st.markdown(
        f'<div class="ub-header">'
        f'{logo_img_html(78, "ub-logo-header")}'
        f'<div>'
        f'<div class="ub-title">USTH<span>Brain</span></div>'
        f'<div class="ub-subtitle">Votre assistant IA de l\'USTHB · Réponses officielles vérifiées</div>'
        f'</div>'
        f'<div class="{status_cls}">{html.escape(status_txt)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    # Compact test-question selector card (Q01–Q15)
    placeholder_opt = "Sélectionner une question officielle (Q01–Q15)…"
    q_map = {f"{q.question_id}  ·  [{q.type}]  {q.question}": q for q in test_questions}
    q_options: List[str] = [placeholder_opt] + list(q_map.keys())

    with st.container(border=True):
        st.markdown(
            '<div class="ub-card-eyebrow">Questions de test · questions_test.csv</div>',
            unsafe_allow_html=True,
        )
        col_sel, col_btn = st.columns([4.2, 1], vertical_alignment="center")
        with col_sel:
            chosen_q_label = st.selectbox(
                "Questions de test",
                options=q_options,
                index=0,
                key="selected_test_question",
                label_visibility="collapsed",
            )
        selected_test_q: Optional[TestQuestion] = q_map.get(chosen_q_label)
        with col_btn:
            st.button(
                "Tester",
                type="primary",
                key="run_selected_q",
                use_container_width=True,
                disabled=(selected_test_q is None),
                on_click=_queue_prompt if selected_test_q is not None else None,
                args=(selected_test_q.question, selected_test_q)
                if selected_test_q is not None
                else (),
            )

    # Bottom floating pill composer
    user_input = st.chat_input("Écrivez votre question à USTHBrain…")
    if user_input:
        matched_q = next(
            (q for q in test_questions if q.question.strip() == user_input.strip()), None
        )
        st.session_state._queued_prompt = user_input
        st.session_state._queued_expected = matched_q

    queued_prompt: Optional[str] = st.session_state._queued_prompt
    queued_expected: Optional[TestQuestion] = st.session_state._queued_expected

    # Conversation stream or large mascot welcome view
    if not st.session_state.messages and not queued_prompt:
        st.markdown(
            '<div class="ub-welcome">'
            f'{logo_img_html(172, "ub-logo-hero")}'
            '<div class="ub-welcome-badge">Réponses vérifiées & sourcées</div>'
            '<h2>Comment puis-je vous aider ?</h2>'
            '<p>Discutez naturellement ci-dessous ou sélectionnez une question de test. '
            'Chaque réponse s\'appuie uniquement sur les documents officiels de l\'université.</p>'
            '</div>'
            '<div class="ub-sug-heading">Exemples rapides</div>',
            unsafe_allow_html=True,
        )
        col1, col2 = st.columns(2)
        for i, (label, q_text) in enumerate(SUGGESTIONS):
            target_col = col1 if i % 2 == 0 else col2
            matched_sug = next((q for q in test_questions if q.question == q_text), None)
            btn_label = f"**{label}**  \n{q_text}"
            target_col.button(
                btn_label,
                key=f"sug_{i}",
                use_container_width=True,
                on_click=_queue_prompt,
                args=(q_text, matched_sug),
            )
    else:
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                render_user_bubble(msg["content"], msg.get("ts", ""))
            else:
                render_assistant_bubble(
                    msg["rag_resp"],
                    msg.get("llm_resp"),
                    expected=msg.get("expected"),
                    timestamp=msg.get("ts", ""),
                )

    if queued_prompt:
        st.session_state._queued_prompt = None
        st.session_state._queued_expected = None
        handle_query(queued_prompt, pipeline, compare_mode, expected=queued_expected)
        st.rerun()


if __name__ == "__main__":
    main()
