"""USTHBrain visual identity, design tokens, SVG assets, CSS theme, and Plotly dark template."""
from __future__ import annotations

from typing import Any, Dict

import streamlit as st

# ---------------------------------------------------------------------------
# Color Tokens — Dark Midnight Academic Luxury (USTHB Royal Blue + Brushed Gold)
# ---------------------------------------------------------------------------
BG_CANVAS = "#081120"
BG_SIDEBAR = "#060D1A"
BG_CARD = "rgba(15, 29, 52, 0.78)"
BG_CARD_SOLID = "#0F1D34"
BG_CARD_HOVER = "rgba(21, 39, 70, 0.88)"
BORDER_SUBTLE = "rgba(148, 163, 184, 0.14)"
BORDER_STRONG = "rgba(148, 163, 184, 0.24)"

BLUE_PRIMARY = "#2563EB"
BLUE_LIGHT = "#38BDF8"
BLUE_GLOW = "rgba(37, 99, 235, 0.22)"

GOLD_ACCENT = "#D4AF37"
GOLD_SOFT = "#E7C96B"
GOLD_GLOW = "rgba(212, 175, 55, 0.18)"

EMERALD = "#10B981"
EMERALD_BG = "rgba(16, 185, 129, 0.12)"
AMBER = "#F59E0B"
AMBER_BG = "rgba(245, 158, 11, 0.12)"
ROSE = "#F43F5E"
ROSE_BG = "rgba(244, 63, 94, 0.12)"

TEXT_PRIMARY = "#F1F5F9"
TEXT_SECONDARY = "#CBD5E1"
TEXT_MUTED = "#94A3B8"
TEXT_DIM = "#64748B"

FONT_UI = "'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, monospace"

# ---------------------------------------------------------------------------
# Brand Crest SVG — Geometric Neural Lattice inside Hexagonal USTHB Shield
# ---------------------------------------------------------------------------
USTHBRAIN_LOGO_SVG = """
<svg width="{size}" height="{size}" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-label="Logo USTHBrain">
  <defs>
    <linearGradient id="ub-hex-stroke" x1="8" y1="4" x2="56" y2="60" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#38BDF8"/>
      <stop offset="52%" stop-color="#2563EB"/>
      <stop offset="100%" stop-color="#D4AF37"/>
    </linearGradient>
    <linearGradient id="ub-hex-fill" x1="10" y1="6" x2="54" y2="58" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#112447"/>
      <stop offset="100%" stop-color="#081224"/>
    </linearGradient>
    <linearGradient id="ub-core" x1="20" y1="18" x2="44" y2="46" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#38BDF8"/>
      <stop offset="100%" stop-color="#D4AF37"/>
    </linearGradient>
  </defs>
  <!-- Outer hexagonal crest -->
  <path d="M32 3L57 17.5V46.5L32 61L7 46.5V17.5L32 3Z" fill="url(#ub-hex-fill)" stroke="url(#ub-hex-stroke)" stroke-width="2.2"/>
  <!-- Inner subtle architectural frame -->
  <path d="M32 8.5L52 20V44L32 55.5L12 44V20L32 8.5Z" stroke="rgba(212,175,55,0.28)" stroke-width="1" stroke-dasharray="2 2"/>
  <!-- Neural lattice connections -->
  <g stroke="url(#ub-core)" stroke-width="1.5" stroke-linecap="round" opacity="0.88">
    <line x1="32" y1="17" x2="21" y2="25"/>
    <line x1="32" y1="17" x2="43" y2="25"/>
    <line x1="21" y1="25" x2="21" y2="39"/>
    <line x1="43" y1="25" x2="43" y2="39"/>
    <line x1="21" y1="39" x2="32" y2="47"/>
    <line x1="43" y1="39" x2="32" y2="47"/>
    <line x1="21" y1="25" x2="32" y2="32"/>
    <line x1="43" y1="25" x2="32" y2="32"/>
    <line x1="21" y1="39" x2="32" y2="32"/>
    <line x1="43" y1="39" x2="32" y2="32"/>
    <line x1="32" y1="17" x2="32" y2="32"/>
    <line x1="32" y1="32" x2="32" y2="47"/>
  </g>
  <!-- Neural nodes -->
  <circle cx="32" cy="17" r="3" fill="#38BDF8"/>
  <circle cx="21" cy="25" r="2.7" fill="#60A5FA"/>
  <circle cx="43" cy="25" r="2.7" fill="#60A5FA"/>
  <circle cx="21" cy="39" r="2.7" fill="#38BDF8"/>
  <circle cx="43" cy="39" r="2.7" fill="#38BDF8"/>
  <circle cx="32" cy="47" r="3" fill="#D4AF37"/>
  <!-- Central core gold spark -->
  <circle cx="32" cy="32" r="4.6" fill="#0B1930" stroke="#D4AF37" stroke-width="2"/>
  <circle cx="32" cy="32" r="1.9" fill="#E7C96B"/>
</svg>
""".strip()


def get_logo_svg(size: int = 44) -> str:
    """Return the USTHBrain hexagonal neural crest SVG at the given pixel size."""
    return USTHBRAIN_LOGO_SVG.format(size=size)


# ---------------------------------------------------------------------------
# Crisp Monoline SVG Icons (Lucide-inspired, zero emojis)
# ---------------------------------------------------------------------------
_ICON_PATHS: Dict[str, str] = {
    "sparkles": '<path d="M12 3l1.9 5.8L20 11l-6.1 2.2L12 19l-1.9-5.8L4 11l6.1-2.2L12 3z"/><path d="M19 3v4M21 5h-4"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M9 12l2 2 4-4"/>',
    "shield_off": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M15 9l-6 6M9 9l6 6"/>',
    "scale": '<path d="M12 3v18"/><path d="M5 7h14"/><path d="M3 14l3-7 3 7a3 3 0 01-6 0z"/><path d="M15 14l3-7 3 7a3 3 0 01-6 0z"/><path d="M8 21h8"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M7 16v-5"/><path d="M12 16V8"/><path d="M17 16v-3"/>',
    "book": '<path d="M4 19.5A2.5 2.5 0 016.5 17H20"/><path d="M6.5 2H20v20H6.5A2.5 2.5 0 014 19.5v-15A2.5 2.5 0 016.5 2z"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M9 1v3M15 1v3M9 20v3M15 20v3M20 9h3M20 14h3M1 9h3M1 14h3"/>',
    "doc": '<path d="M14 2H6a2 2 0 00-2 2v16a2 2 0 002 2h12a2 2 0 002-2V8z"/><path d="M14 2v6h6"/><path d="M8 13h8M8 17h5"/>',
    "clock": '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    "search": '<circle cx="11" cy="11" r="7"/><path d="M21 21l-4.3-4.3"/>',
    "layers": '<path d="M12 2L2 7l10 5 10-5-10-5z"/><path d="M2 17l10 5 10-5"/><path d="M2 12l10 5 10-5"/>',
    "bolt": '<path d="M13 2L3 14h7l-1 8 10-12h-7l1-8z"/>',
    "check": '<circle cx="12" cy="12" r="9"/><path d="M8.5 12.5l2.3 2.3 4.7-5.3"/>',
    "warning": '<path d="M10.3 3.9L1.8 18a2 2 0 001.7 3h17a2 2 0 001.7-3L13.7 3.9a2 2 0 00-3.4 0z"/><path d="M12 9v4M12 17h.01"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 16v-4M12 8h.01"/>',
    "target": '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="5"/><circle cx="12" cy="12" r="1.5"/>',
    "lock": '<rect x="4" y="11" width="16" height="10" rx="2"/><path d="M8 11V7a4 4 0 018 0v4"/>',
    "external": '<path d="M18 13v6a2 2 0 01-2 2H5a2 2 0 01-2-2V8a2 2 0 012-2h6"/><path d="M15 3h6v6"/><path d="M10 14L21 3"/>',
    "database": '<ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v14c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/><path d="M4 12c0 1.7 3.6 3 8 3s8-1.3 8-3"/>',
    "sliders": '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"/>',
    "ban": '<circle cx="12" cy="12" r="9"/><path d="M5.6 5.6l12.8 12.8"/>',
    "quote": '<path d="M3 21c3 0 7-1 7-8V5H4v7h3c0 3-1 5-4 6v3zM14 21c3 0 7-1 7-8V5h-6v7h3c0 3-1 5-4 6v3z"/>',
    "arrow_right": '<path d="M5 12h14"/><path d="M13 6l6 6-6 6"/>',
}


def icon_svg(name: str, size: int = 16, color: str = "currentColor", stroke_width: float = 1.8) -> str:
    """Return an inline monoline SVG icon."""
    body = _ICON_PATHS.get(name, _ICON_PATHS["info"])
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="{stroke_width}" stroke-linecap="round" '
        f'stroke-linejoin="round" style="flex-shrink:0;vertical-align:middle;">{body}</svg>'
    )


# ---------------------------------------------------------------------------
# Global Dark Midnight Academic Luxury Stylesheet
# ---------------------------------------------------------------------------
def get_global_css() -> str:
    """Build the complete injected stylesheet for USTHBrain."""
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

:root {{
  --ub-canvas: {BG_CANVAS};
  --ub-sidebar: {BG_SIDEBAR};
  --ub-card: {BG_CARD};
  --ub-card-solid: {BG_CARD_SOLID};
  --ub-border: {BORDER_SUBTLE};
  --ub-border-strong: {BORDER_STRONG};
  --ub-blue: {BLUE_PRIMARY};
  --ub-sky: {BLUE_LIGHT};
  --ub-gold: {GOLD_ACCENT};
  --ub-gold-soft: {GOLD_SOFT};
  --ub-emerald: {EMERALD};
  --ub-amber: {AMBER};
  --ub-rose: {ROSE};
  --ub-text: {TEXT_PRIMARY};
  --ub-text-2: {TEXT_SECONDARY};
  --ub-muted: {TEXT_MUTED};
  --ub-dim: {TEXT_DIM};
  --ub-font-ui: {FONT_UI};
  --ub-font-mono: {FONT_MONO};
}}

/* Global canvas with subtle royal-indigo + academic-gold radial mesh */
html, body, [class*="css"] {{
  font-family: var(--ub-font-ui);
}}

.stApp {{
  background-color: {BG_CANVAS};
  background-image:
    radial-gradient(ellipse 80% 50% at 12% -10%, rgba(37, 99, 235, 0.16), transparent 60%),
    radial-gradient(ellipse 60% 45% at 92% 4%, rgba(212, 175, 55, 0.08), transparent 55%),
    radial-gradient(ellipse 55% 40% at 50% 105%, rgba(56, 189, 248, 0.07), transparent 60%);
  background-attachment: fixed;
  color: {TEXT_PRIMARY};
}}

/* Hide Streamlit default clutter while keeping sidebar toggle reachable */
#MainMenu, footer {{ visibility: hidden; height: 0; }}
[data-testid="stDecoration"] {{ display: none; }}
[data-testid="stDeployButton"] {{ display: none; }}
[data-testid="stHeader"] {{
  background: rgba(8, 17, 32, 0.45);
  backdrop-filter: blur(8px);
}}
[data-testid="stToolbar"] {{
  right: 0.75rem;
}}

/* Main container spacing */
.main .block-container {{
  padding-top: 1.4rem;
  padding-bottom: 3rem;
  max-width: 1320px;
}}

/* Typography defaults */
h1, h2, h3, h4 {{
  font-family: var(--ub-font-ui) !important;
  letter-spacing: -0.02em;
  color: {TEXT_PRIMARY};
}}
p, li {{
  color: {TEXT_SECONDARY};
}}
code, pre, .ub-mono {{
  font-family: var(--ub-font-mono) !important;
}}

/* Sidebar — Executive Navigation Rail */
section[data-testid="stSidebar"] {{
  background: linear-gradient(180deg, rgba(6, 13, 26, 0.98) 0%, rgba(8, 17, 32, 0.98) 100%);
  border-right: 1px solid rgba(148, 163, 184, 0.12);
}}
section[data-testid="stSidebar"] .block-container {{
  padding-top: 1.25rem;
  padding-bottom: 1.25rem;
}}

/* Sidebar pill navigation built on st.radio */
section[data-testid="stSidebar"] [data-testid="stRadio"] > label {{
  font-size: 0.68rem !important;
  text-transform: uppercase;
  letter-spacing: 0.12em;
  font-weight: 700;
  color: {TEXT_DIM} !important;
  margin-bottom: 0.35rem;
}}
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] {{
  display: flex;
  flex-direction: column;
  gap: 0.32rem;
}}
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label {{
  position: relative;
  width: 100%;
  padding: 0.62rem 0.85rem !important;
  border-radius: 10px;
  border: 1px solid transparent;
  background: transparent;
  cursor: pointer;
  transition: all 160ms ease;
  margin: 0 !important;
}}
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label > div:first-child {{
  display: none !important;
}}
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label p {{
  font-size: 0.88rem !important;
  font-weight: 500 !important;
  color: {TEXT_MUTED} !important;
  margin: 0 !important;
  transition: color 160ms ease;
}}
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:hover {{
  background: rgba(37, 99, 235, 0.10);
  border-color: rgba(56, 189, 248, 0.18);
}}
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:hover p {{
  color: {TEXT_PRIMARY} !important;
}}
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) {{
  background: linear-gradient(90deg, rgba(212, 175, 55, 0.14) 0%, rgba(37, 99, 235, 0.14) 100%);
  border-color: rgba(212, 175, 55, 0.35);
  box-shadow: inset 3px 0 0 {GOLD_ACCENT}, 0 4px 18px rgba(0, 0, 0, 0.22);
}}
section[data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] label:has(input:checked) p {{
  color: {TEXT_PRIMARY} !important;
  font-weight: 600 !important;
}}

/* Sidebar brand block */
.ub-brand {{
  display: flex;
  align-items: center;
  gap: 0.72rem;
  padding: 0.4rem 0.25rem 0.9rem 0.25rem;
  border-bottom: 1px solid rgba(212, 175, 55, 0.18);
  margin-bottom: 1rem;
}}
.ub-brand-title {{
  font-size: 1.18rem;
  font-weight: 800;
  letter-spacing: -0.025em;
  line-height: 1.1;
  background: linear-gradient(90deg, #F8FAFC 0%, #93C5FD 65%, #E7C96B 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}}
.ub-brand-sub {{
  font-size: 0.67rem;
  font-weight: 600;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: {TEXT_DIM};
  margin-top: 0.15rem;
}}
.ub-sidebar-footer {{
  margin-top: 1.1rem;
  padding: 0.78rem 0.85rem;
  border-radius: 12px;
  background: rgba(15, 29, 52, 0.56);
  border: 1px solid rgba(148, 163, 184, 0.12);
  font-size: 0.75rem;
  color: {TEXT_MUTED};
}}
.ub-sidebar-row {{
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.22rem 0;
}}
.ub-sidebar-key {{
  color: {TEXT_DIM};
  font-size: 0.72rem;
}}
.ub-sidebar-val {{
  font-family: var(--ub-font-mono);
  font-size: 0.72rem;
  color: {TEXT_PRIMARY};
  font-weight: 500;
}}

/* Executive Hero Header */
.ub-hero {{
  position: relative;
  overflow: hidden;
  padding: 1.35rem 1.65rem;
  border-radius: 16px;
  background:
    linear-gradient(135deg, rgba(17, 34, 64, 0.90) 0%, rgba(11, 23, 44, 0.82) 60%, rgba(16, 30, 56, 0.86) 100%);
  border: 1px solid rgba(148, 163, 184, 0.16);
  box-shadow: 0 12px 40px rgba(0, 0, 0, 0.30), inset 0 1px 0 rgba(255, 255, 255, 0.05);
  margin-bottom: 1.15rem;
  animation: ub-fade 280ms ease-out;
}}
.ub-hero::before {{
  content: "";
  position: absolute;
  top: 0;
  left: 0;
  right: 0;
  height: 2px;
  background: linear-gradient(90deg, transparent 0%, {BLUE_PRIMARY} 28%, {BLUE_LIGHT} 52%, {GOLD_ACCENT} 78%, transparent 100%);
  opacity: 0.85;
}}
.ub-hero-row {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  flex-wrap: wrap;
}}
.ub-hero-left {{
  display: flex;
  align-items: center;
  gap: 1rem;
}}
.ub-hero-kicker {{
  font-size: 0.69rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.13em;
  color: {GOLD_SOFT};
  margin-bottom: 0.18rem;
}}
.ub-hero-title {{
  font-size: 1.55rem;
  font-weight: 800;
  letter-spacing: -0.03em;
  line-height: 1.15;
  color: {TEXT_PRIMARY};
  margin: 0;
}}
.ub-hero-tagline {{
  font-size: 0.88rem;
  color: {TEXT_MUTED};
  margin-top: 0.22rem;
}}
.ub-hero-badges {{
  display: flex;
  align-items: center;
  gap: 0.5rem;
  flex-wrap: wrap;
}}

/* Section Header */
.ub-section-hdr {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  padding-bottom: 0.72rem;
  border-bottom: 1px solid rgba(148, 163, 184, 0.12);
  margin-bottom: 1.1rem;
  animation: ub-fade 240ms ease-out;
}}
.ub-section-title {{
  display: flex;
  align-items: center;
  gap: 0.6rem;
  font-size: 1.28rem;
  font-weight: 700;
  color: {TEXT_PRIMARY};
  letter-spacing: -0.02em;
}}
.ub-section-sub {{
  font-size: 0.84rem;
  color: {TEXT_MUTED};
  margin-top: 0.18rem;
}}

/* Pills & Status Dots */
.ub-pill {{
  display: inline-flex;
  align-items: center;
  gap: 0.36rem;
  padding: 0.24rem 0.62rem;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.01em;
  border: 1px solid transparent;
  white-space: nowrap;
}}
.ub-pill-mono {{
  font-family: var(--ub-font-mono);
  font-size: 0.69rem;
}}
.ub-pill-blue {{
  background: rgba(37, 99, 235, 0.16);
  border-color: rgba(56, 189, 248, 0.28);
  color: #7DD3FC;
}}
.ub-pill-gold {{
  background: rgba(212, 175, 55, 0.14);
  border-color: rgba(212, 175, 55, 0.34);
  color: {GOLD_SOFT};
}}
.ub-pill-emerald {{
  background: {EMERALD_BG};
  border-color: rgba(16, 185, 129, 0.34);
  color: #6EE7B7;
}}
.ub-pill-amber {{
  background: {AMBER_BG};
  border-color: rgba(245, 158, 11, 0.34);
  color: #FCD34D;
}}
.ub-pill-rose {{
  background: {ROSE_BG};
  border-color: rgba(244, 63, 94, 0.34);
  color: #FDA4AF;
}}
.ub-pill-slate {{
  background: rgba(148, 163, 184, 0.10);
  border-color: rgba(148, 163, 184, 0.20);
  color: {TEXT_SECONDARY};
}}
.ub-dot {{
  width: 7px;
  height: 7px;
  border-radius: 50%;
  display: inline-block;
}}
.ub-dot-online {{
  background: {EMERALD};
  box-shadow: 0 0 8px rgba(16, 185, 129, 0.85);
}}
.ub-dot-offline {{
  background: {ROSE};
  box-shadow: 0 0 8px rgba(244, 63, 94, 0.7);
}}
.ub-dot-amber {{
  background: {AMBER};
  box-shadow: 0 0 8px rgba(245, 158, 11, 0.7);
}}

/* Glass Cards */
.ub-card {{
  background: {BG_CARD};
  backdrop-filter: blur(12px);
  border: 1px solid {BORDER_SUBTLE};
  border-radius: 14px;
  padding: 1.15rem 1.25rem;
  box-shadow: 0 8px 28px rgba(0, 0, 0, 0.22);
  transition: border-color 180ms ease, transform 180ms ease, background 180ms ease;
}}
.ub-card:hover {{
  border-color: rgba(148, 163, 184, 0.24);
}}

/* KPI Executive Cards */
.ub-kpi {{
  position: relative;
  overflow: hidden;
  background: {BG_CARD};
  backdrop-filter: blur(12px);
  border: 1px solid {BORDER_SUBTLE};
  border-radius: 14px;
  padding: 1rem 1.15rem;
  box-shadow: 0 6px 24px rgba(0, 0, 0, 0.20);
  transition: transform 180ms ease, border-color 180ms ease;
}}
.ub-kpi:hover {{
  transform: translateY(-2px);
  border-color: rgba(56, 189, 248, 0.30);
}}
.ub-kpi-top {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 0.45rem;
}}
.ub-kpi-label {{
  font-size: 0.72rem;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: {TEXT_MUTED};
}}
.ub-kpi-value {{
  font-family: var(--ub-font-mono);
  font-size: 1.68rem;
  font-weight: 600;
  color: {TEXT_PRIMARY};
  line-height: 1.1;
  letter-spacing: -0.02em;
}}
.ub-kpi-sub {{
  font-size: 0.74rem;
  color: {TEXT_DIM};
  margin-top: 0.32rem;
}}
.ub-kpi-accent-bar {{
  position: absolute;
  bottom: 0;
  left: 0;
  right: 0;
  height: 2px;
}}

/* Chat Messages */
.ub-msg-user {{
  display: flex;
  justify-content: flex-end;
  margin: 0.75rem 0 0.55rem 0;
  animation: ub-fade 200ms ease-out;
}}
.ub-msg-user-bubble {{
  max-width: 78%;
  padding: 0.78rem 1.1rem;
  border-radius: 14px 14px 4px 14px;
  background: linear-gradient(135deg, rgba(37, 99, 235, 0.28) 0%, rgba(29, 78, 216, 0.20) 100%);
  border: 1px solid rgba(56, 189, 248, 0.30);
  color: {TEXT_PRIMARY};
  font-size: 0.94rem;
  line-height: 1.5;
  box-shadow: 0 6px 20px rgba(0, 0, 0, 0.18);
}}
.ub-msg-user-role {{
  font-size: 0.66rem;
  text-transform: uppercase;
  letter-spacing: 0.09em;
  font-weight: 700;
  color: #93C5FD;
  margin-bottom: 0.2rem;
  text-align: right;
}}

/* Verified Answer Card */
.ub-answer-card {{
  background: linear-gradient(160deg, rgba(15, 29, 52, 0.90) 0%, rgba(10, 21, 39, 0.90) 100%);
  backdrop-filter: blur(12px);
  border: 1px solid rgba(16, 185, 129, 0.26);
  border-left: 3px solid {EMERALD};
  border-radius: 14px;
  padding: 1.15rem 1.3rem;
  box-shadow: 0 10px 32px rgba(0, 0, 0, 0.25);
  margin: 0.45rem 0 0.7rem 0;
  animation: ub-fade 240ms ease-out;
}}
.ub-answer-card-multi {{
  border-color: rgba(245, 158, 11, 0.32);
  border-left-color: {AMBER};
}}
.ub-answer-hdr {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.6rem;
  flex-wrap: wrap;
  margin-bottom: 0.75rem;
}}
.ub-answer-body {{
  color: {TEXT_PRIMARY};
  font-size: 0.95rem;
  line-height: 1.65;
  margin-bottom: 0.85rem;
}}
.ub-answer-body p {{
  color: {TEXT_PRIMARY};
  margin: 0 0 0.55rem 0;
}}
.ub-answer-body p:last-child {{
  margin-bottom: 0;
}}

/* Refusal Card */
.ub-refusal-card {{
  background: linear-gradient(160deg, rgba(44, 15, 28, 0.62) 0%, rgba(15, 23, 42, 0.88) 100%);
  border: 1px solid rgba(244, 63, 94, 0.34);
  border-left: 3px solid {ROSE};
  border-radius: 14px;
  padding: 1.15rem 1.3rem;
  margin: 0.45rem 0 0.7rem 0;
  animation: ub-fade 240ms ease-out;
}}
.ub-refusal-title {{
  font-size: 1rem;
  font-weight: 700;
  color: #FECDD3;
  margin: 0.2rem 0 0.35rem 0;
}}
.ub-refusal-note {{
  font-size: 0.84rem;
  color: {TEXT_MUTED};
  line-height: 1.5;
}}

/* Grounding Meter */
.ub-meter-wrap {{
  display: flex;
  align-items: center;
  gap: 0.7rem;
  margin-top: 0.75rem;
  padding-top: 0.72rem;
  border-top: 1px solid rgba(148, 163, 184, 0.11);
  flex-wrap: wrap;
}}
.ub-meter-label {{
  font-size: 0.72rem;
  color: {TEXT_MUTED};
  font-weight: 600;
  white-space: nowrap;
}}
.ub-meter-track {{
  position: relative;
  flex: 1;
  min-width: 120px;
  max-width: 240px;
  height: 7px;
  border-radius: 999px;
  background: rgba(148, 163, 184, 0.16);
  overflow: visible;
}}
.ub-meter-fill {{
  height: 100%;
  border-radius: 999px;
  transition: width 360ms ease;
}}
.ub-meter-thresh {{
  position: absolute;
  top: -3px;
  width: 2px;
  height: 13px;
  background: {GOLD_ACCENT};
  border-radius: 2px;
}}

/* Inline Citation Pills */
.ub-cite-row {{
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
  margin-top: 0.65rem;
}}
.ub-cite-pill {{
  display: inline-flex;
  align-items: center;
  gap: 0.36rem;
  padding: 0.24rem 0.62rem;
  border-radius: 8px;
  background: rgba(37, 99, 235, 0.13);
  border: 1px solid rgba(56, 189, 248, 0.25);
  color: #BAE6FD;
  font-family: var(--ub-font-mono);
  font-size: 0.71rem;
  font-weight: 500;
  text-decoration: none;
}}
.ub-cite-pill-gold {{
  background: rgba(212, 175, 55, 0.11);
  border-color: rgba(212, 175, 55, 0.30);
  color: {GOLD_SOFT};
}}

/* Verbatim Excerpt Card */
.ub-quote-card {{
  background: rgba(9, 18, 34, 0.80);
  border: 1px solid rgba(148, 163, 184, 0.13);
  border-left: 3px solid {GOLD_ACCENT};
  border-radius: 10px;
  padding: 0.85rem 1rem;
  margin-bottom: 0.58rem;
}}
.ub-quote-hdr {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.5rem;
  flex-wrap: wrap;
  margin-bottom: 0.42rem;
}}
.ub-quote-doc {{
  font-family: var(--ub-font-mono);
  font-size: 0.75rem;
  font-weight: 600;
  color: {GOLD_SOFT};
}}
.ub-quote-text {{
  font-size: 0.86rem;
  line-height: 1.58;
  color: {TEXT_SECONDARY};
  font-style: italic;
  margin: 0.3rem 0 0.5rem 0;
  padding-left: 0.15rem;
}}
.ub-quote-meta {{
  display: flex;
  align-items: center;
  gap: 0.8rem;
  flex-wrap: wrap;
  font-size: 0.71rem;
  color: {TEXT_DIM};
  font-family: var(--ub-font-mono);
}}

/* Duel Cards */
.ub-duel-card {{
  background: {BG_CARD};
  border: 1px solid {BORDER_SUBTLE};
  border-radius: 14px;
  padding: 1.2rem 1.3rem;
  height: 100%;
  box-shadow: 0 10px 30px rgba(0, 0, 0, 0.24);
}}
.ub-duel-llm {{
  border-top: 3px solid {AMBER};
}}
.ub-duel-rag {{
  border-top: 3px solid {EMERALD};
}}
.ub-duel-delta {{
  background: linear-gradient(90deg, rgba(212, 175, 55, 0.10) 0%, rgba(16, 185, 129, 0.10) 50%, rgba(37, 99, 235, 0.12) 100%);
  border: 1px solid rgba(212, 175, 55, 0.26);
  border-radius: 12px;
  padding: 0.82rem 1.15rem;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
  flex-wrap: wrap;
  margin-bottom: 1rem;
}}

/* Document Library Card */
.ub-doc-card {{
  background: {BG_CARD};
  border: 1px solid {BORDER_SUBTLE};
  border-radius: 13px;
  padding: 0.95rem 1.05rem;
  margin-bottom: 0.45rem;
  transition: border-color 160ms ease, transform 160ms ease;
}}
.ub-doc-card:hover {{
  border-color: rgba(56, 189, 248, 0.34);
  transform: translateY(-1px);
}}
.ub-doc-title {{
  font-size: 0.96rem;
  font-weight: 700;
  color: {TEXT_PRIMARY};
  margin: 0.38rem 0 0.25rem 0;
  line-height: 1.3;
}}
.ub-doc-meta {{
  display: flex;
  flex-wrap: wrap;
  gap: 0.65rem;
  font-family: var(--ub-font-mono);
  font-size: 0.70rem;
  color: {TEXT_DIM};
  margin-top: 0.35rem;
}}

/* Status Banner */
.ub-banner {{
  display: flex;
  align-items: flex-start;
  gap: 0.72rem;
  padding: 0.82rem 1rem;
  border-radius: 11px;
  font-size: 0.84rem;
  line-height: 1.48;
  margin: 0.5rem 0 0.85rem 0;
  border: 1px solid transparent;
}}
.ub-banner-info {{
  background: rgba(37, 99, 235, 0.12);
  border-color: rgba(56, 189, 248, 0.26);
  color: #BAE6FD;
}}
.ub-banner-success {{
  background: {EMERALD_BG};
  border-color: rgba(16, 185, 129, 0.30);
  color: #A7F3D0;
}}
.ub-banner-warning {{
  background: {AMBER_BG};
  border-color: rgba(245, 158, 11, 0.30);
  color: #FDE68A;
}}
.ub-banner-error {{
  background: {ROSE_BG};
  border-color: rgba(244, 63, 94, 0.32);
  color: #FECDD3;
}}

/* Quick Prompt Empty-State Intro */
.ub-empty-title {{
  font-size: 1.05rem;
  font-weight: 700;
  color: {TEXT_PRIMARY};
  margin: 0.35rem 0 0.2rem 0;
}}
.ub-empty-sub {{
  font-size: 0.84rem;
  color: {TEXT_MUTED};
  margin-bottom: 0.9rem;
}}

/* Buttons */
.stButton > button, .stDownloadButton > button {{
  font-family: var(--ub-font-ui) !important;
  font-weight: 600 !important;
  font-size: 0.84rem !important;
  border-radius: 10px !important;
  border: 1px solid rgba(148, 163, 184, 0.22) !important;
  background: rgba(15, 29, 52, 0.82) !important;
  color: {TEXT_PRIMARY} !important;
  padding: 0.5rem 0.95rem !important;
  transition: all 160ms ease !important;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
  border-color: rgba(56, 189, 248, 0.52) !important;
  background: rgba(26, 48, 84, 0.92) !important;
  transform: translateY(-1px);
  box-shadow: 0 6px 18px rgba(37, 99, 235, 0.22);
}}
.stButton > button[kind="primary"] {{
  background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
  border-color: rgba(96, 165, 250, 0.45) !important;
  color: #FFFFFF !important;
  box-shadow: 0 4px 16px rgba(37, 99, 235, 0.32);
}}
.stButton > button[kind="primary"]:hover {{
  background: linear-gradient(135deg, #3B82F6 0%, #2563EB 100%) !important;
  box-shadow: 0 8px 24px rgba(37, 99, 235, 0.42);
}}

/* Inputs & Chat Input */
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea,
[data-testid="stSelectbox"] > div > div {{
  background: rgba(10, 21, 39, 0.86) !important;
  border: 1px solid rgba(148, 163, 184, 0.20) !important;
  border-radius: 10px !important;
  color: {TEXT_PRIMARY} !important;
  font-family: var(--ub-font-ui) !important;
}}
[data-testid="stTextInput"] input:focus,
[data-testid="stTextArea"] textarea:focus {{
  border-color: rgba(56, 189, 248, 0.55) !important;
  box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.22) !important;
}}

[data-testid="stChatInput"] {{
  background: transparent !important;
}}
[data-testid="stChatInput"] > div {{
  background: rgba(13, 25, 46, 0.92) !important;
  border: 1px solid rgba(56, 189, 248, 0.28) !important;
  border-radius: 14px !important;
  box-shadow: 0 8px 28px rgba(0, 0, 0, 0.30) !important;
}}
[data-testid="stChatInput"] textarea {{
  color: {TEXT_PRIMARY} !important;
  font-family: var(--ub-font-ui) !important;
}}

/* Expanders */
[data-testid="stExpander"] {{
  background: rgba(12, 24, 44, 0.68) !important;
  border: 1px solid rgba(148, 163, 184, 0.14) !important;
  border-radius: 11px !important;
  margin-bottom: 0.55rem !important;
}}
[data-testid="stExpander"] summary {{
  color: {TEXT_SECONDARY} !important;
  font-size: 0.83rem !important;
  font-weight: 600 !important;
}}
[data-testid="stExpander"] summary:hover {{
  color: {TEXT_PRIMARY} !important;
}}

/* Tabs */
[data-testid="stTabs"] [role="tablist"] {{
  gap: 0.45rem;
  border-bottom: 1px solid rgba(148, 163, 184, 0.14);
}}
[data-testid="stTabs"] [role="tab"] {{
  border-radius: 8px 8px 0 0;
  color: {TEXT_MUTED};
  font-weight: 600;
  font-size: 0.84rem;
  padding: 0.48rem 0.9rem;
}}
[data-testid="stTabs"] [role="tab"][aria-selected="true"] {{
  color: {GOLD_SOFT} !important;
  border-bottom: 2px solid {GOLD_ACCENT} !important;
}}

/* Dataframe container */
[data-testid="stDataFrame"] {{
  border: 1px solid rgba(148, 163, 184, 0.14);
  border-radius: 12px;
  overflow: hidden;
}}

/* Divider */
hr {{
  border-color: rgba(148, 163, 184, 0.12) !important;
}}

/* Animations */
@keyframes ub-fade {{
  from {{ opacity: 0; transform: translateY(5px); }}
  to {{ opacity: 1; transform: translateY(0); }}
}}

/* Architecture SVG container */
.ub-arch-box {{
  background: rgba(9, 18, 34, 0.78);
  border: 1px solid rgba(148, 163, 184, 0.15);
  border-radius: 14px;
  padding: 1rem;
  overflow-x: auto;
}}
</style>
""".strip()


def apply_theme() -> None:
    """Inject USTHBrain global CSS into the active Streamlit page."""
    st.markdown(get_global_css(), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Plotly Transparent Dark Theme
# ---------------------------------------------------------------------------
def plotly_dark_layout(**overrides: Any) -> Dict[str, Any]:
    """Return a cohesive transparent dark Plotly layout dictionary."""
    base: Dict[str, Any] = {
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(8,17,32,0.35)",
        "font": {
            "family": "Plus Jakarta Sans, -apple-system, sans-serif",
            "color": TEXT_SECONDARY,
            "size": 12,
        },
        "title": {
            "font": {"size": 14, "color": TEXT_PRIMARY, "family": "Plus Jakarta Sans, sans-serif"},
            "x": 0.01,
            "xanchor": "left",
        },
        "xaxis": {
            "gridcolor": "rgba(148,163,184,0.10)",
            "linecolor": "rgba(148,163,184,0.20)",
            "tickfont": {"color": TEXT_MUTED, "size": 11},
            "zeroline": False,
        },
        "yaxis": {
            "gridcolor": "rgba(148,163,184,0.10)",
            "linecolor": "rgba(148,163,184,0.20)",
            "tickfont": {"color": TEXT_MUTED, "size": 11},
            "zeroline": False,
        },
        "legend": {
            "bgcolor": "rgba(0,0,0,0)",
            "font": {"color": TEXT_SECONDARY, "size": 11},
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
        },
        "margin": {"l": 44, "r": 24, "t": 48, "b": 42},
        "hoverlabel": {
            "bgcolor": "#0F1D34",
            "bordercolor": "rgba(56,189,248,0.4)",
            "font": {"family": "JetBrains Mono, monospace", "size": 11, "color": TEXT_PRIMARY},
        },
    }
    base.update(overrides)
    return base
