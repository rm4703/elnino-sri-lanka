"""El Niño × Sri Lanka — Climate Intelligence Command Center.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import html
import time

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from streamlit_option_menu import option_menu

from enso_lk import (
    analysis,
    cache,
    districts,
    enso,
    events,
    forecast,
    impacts,
    iod,
    live_weather,
    mjo,
    official,
    report,
    spi,
    vegetation,
    weather,
)
from enso_lk.config import ONI_ELNINO, ONI_LANINA, SEASON_LABELS, SEASONS

# --------------------------------------------------------------------------- #
# Page config & Adaptive Theme Engine (Auto / Dark / Light)
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="El Niño · Sri Lanka",
    page_icon="🌏",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _detect_system_theme() -> str:
    """Detect browser/OS theme from Streamlit context; fall back to 'dark'."""
    try:
        t = getattr(getattr(st, "context", None), "theme", None)
        val = getattr(t, "type", None) if t is not None else None
        if val in ("dark", "light"):
            return val
    except Exception:  # noqa: BLE001
        pass
    return "dark"


THEME_MODE = st.session_state.get("theme_mode", "Dark")
if THEME_MODE not in ("Dark", "Auto", "Light"):
    THEME_MODE = "Dark"
IS_DARK = (THEME_MODE == "Dark") or (THEME_MODE == "Auto" and _detect_system_theme() == "dark")

MAP_STYLE = "carto-darkmatter" if IS_DARK else "carto-positron"
LINE_MAIN = "#F8FAFC" if IS_DARK else "#0F172A"
POLAR_BG = "rgba(15, 23, 42, 0.45)" if IS_DARK else "rgba(241, 245, 249, 0.78)"
GEO_LAND = "#1E293B" if IS_DARK else "#E2E8F0"
GEO_OCEAN = "#0B1221" if IS_DARK else "#EFF6FF"
ROW_BG = "rgba(30,41,59,0.55)" if IS_DARK else "rgba(241,245,249,0.85)"
ROW_TEXT = "#F8FAFC" if IS_DARK else "#0F172A"
ROW_MUTED = "#94A3B8" if IS_DARK else "#64748B"

pio.templates["enso_dark"] = go.layout.Template(
    layout=dict(
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", color="#CBD5E1", size=12.5),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=["#38BDF8", "#FB7185", "#34D399", "#FBBF24", "#A78BFA", "#2DD4BF"],
        xaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.11)",
            linecolor="rgba(148, 163, 184, 0.18)",
            zerolinecolor="rgba(148, 163, 184, 0.25)",
            tickfont=dict(color="#94A3B8", size=11.5),
            title_font=dict(color="#CBD5E1", size=12),
        ),
        yaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.11)",
            linecolor="rgba(148, 163, 184, 0.18)",
            zerolinecolor="rgba(148, 163, 184, 0.25)",
            tickfont=dict(color="#94A3B8", size=11.5),
            title_font=dict(color="#CBD5E1", size=12),
        ),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.03, x=0,
            bgcolor="rgba(0,0,0,0)", font=dict(size=12, color="#CBD5E1"),
        ),
        margin=dict(t=36, r=14, l=12, b=16),
        hoverlabel=dict(
            bgcolor="#0F172A", font_size=12.5, font_family="Inter, sans-serif",
            font_color="#F8FAFC", bordercolor="rgba(56, 189, 248, 0.35)",
        ),
    )
)
pio.templates["enso_light"] = go.layout.Template(
    layout=dict(
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", color="#334155", size=12.5),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=["#0284C7", "#E11D48", "#059669", "#D97706", "#7C3AED", "#0D9488"],
        xaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.22)",
            linecolor="rgba(148, 163, 184, 0.35)",
            zerolinecolor="rgba(100, 116, 139, 0.35)",
            tickfont=dict(color="#475569", size=11.5),
            title_font=dict(color="#334155", size=12),
        ),
        yaxis=dict(
            gridcolor="rgba(148, 163, 184, 0.22)",
            linecolor="rgba(148, 163, 184, 0.35)",
            zerolinecolor="rgba(100, 116, 139, 0.35)",
            tickfont=dict(color="#475569", size=11.5),
            title_font=dict(color="#334155", size=12),
        ),
        legend=dict(
            orientation="h", yanchor="bottom", y=1.03, x=0,
            bgcolor="rgba(0,0,0,0)", font=dict(size=12, color="#334155"),
        ),
        margin=dict(t=36, r=14, l=12, b=16),
        hoverlabel=dict(
            bgcolor="#0F172A", font_size=12.5, font_family="Inter, sans-serif",
            font_color="#F8FAFC", bordercolor="rgba(2, 132, 199, 0.35)",
        ),
    )
)
pio.templates.default = "plotly_dark+enso_dark" if IS_DARK else "plotly_white+enso_light"

PHASE_COLORS = {"El Nino": "#FB7185", "La Nina": "#38BDF8", "Neutral": "#94A3B8"}
PRETTY = {"El Nino": "El Niño", "La Nina": "La Niña", "Neutral": "Neutral"}

# Phase -> (accent_hex, pill_bg, glow_rgba, border_rgba)
PHASE_THEME = {
    "El Nino":    ("#FB7185", "rgba(244, 63, 94, 0.18)",  "rgba(244, 63, 94, 0.24)",  "rgba(251, 113, 133, 0.45)"),
    "Developing": ("#FBBF24", "rgba(245, 158, 11, 0.18)", "rgba(245, 158, 11, 0.22)", "rgba(251, 191, 36, 0.45)"),
    "La Nina":    ("#38BDF8", "rgba(56, 189, 248, 0.18)", "rgba(56, 189, 248, 0.22)", "rgba(56, 189, 248, 0.45)"),
    "Neutral":    ("#94A3B8", "rgba(148, 163, 184, 0.16)", "rgba(56, 189, 248, 0.16)", "rgba(148, 163, 184, 0.35)"),
}

# --------------------------------------------------------------------------- #
# Next-Gen Obsidian Glass Design System (CSS)
# --------------------------------------------------------------------------- #
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&family=Space+Grotesk:wght@600;700&display=swap');

:root {
    --bg-obsidian: #070B14;
    --bg-glass: rgba(15, 23, 42, 0.68);
    --border-glass: rgba(148, 163, 184, 0.15);
    --text-main: #F8FAFC;
    --text-muted: #94A3B8;
    --cyan: #38BDF8;
    --rose: #FB7185;
    --amber: #FBBF24;
    --emerald: #34D399;
}

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    color: var(--text-main);
}

/* Atmospheric Ambient Mesh Backdrop */
.stApp {
    background-color: #070B14;
    background-image:
        radial-gradient(at 8% 4%, rgba(14, 165, 233, 0.15) 0px, transparent 48%),
        radial-gradient(at 92% 10%, rgba(244, 63, 94, 0.11) 0px, transparent 42%),
        radial-gradient(at 50% 96%, rgba(99, 102, 241, 0.10) 0px, transparent 50%);
    background-attachment: fixed;
}

h1, h2, h3, h4 {
    font-family: 'Space Grotesk', 'Inter', sans-serif !important;
    letter-spacing: -0.025em;
    color: #F8FAFC;
}

.block-container {
    padding-top: 1.2rem;
    padding-bottom: 3rem;
    max-width: 1420px;
}

/* Hide Streamlit chrome */
#MainMenu, [data-testid="stDecoration"], footer { visibility: hidden; }
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stAppDeployButton"], [data-testid="stDeployButton"], [data-testid="stToolbarActions"] {
    display: none !important;
}

/* Frosted Glass Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(11, 17, 32, 0.96) 0%, rgba(7, 11, 20, 0.98) 100%);
    border-right: 1px solid rgba(148, 163, 184, 0.12);
}
section[data-testid="stSidebar"] > div:first-child {
    padding-top: 1.15rem;
}
.sb-brand {
    padding: 4px 4px 14px 4px;
    border-bottom: 1px solid rgba(148, 163, 184, 0.12);
    margin-bottom: 12px;
}
.sb-brand-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.66rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #38BDF8;
    margin-bottom: 3px;
}
.sb-brand-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.25rem;
    font-weight: 700;
    background: linear-gradient(135deg, #FFFFFF 0%, #BAE6FD 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.02em;
}
.sb-section-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: #64748B;
    margin: 14px 0 6px 4px;
}
.sb-card {
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 12px;
    padding: 11px 13px;
    margin-top: 8px;
}
.sb-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.78rem;
    padding: 4px 0;
    color: #94A3B8;
}
.sb-row strong {
    font-family: 'JetBrains Mono', monospace;
    color: #F8FAFC;
    font-size: 0.77rem;
}
.sync-dot {
    display: inline-block;
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #34D399;
    box-shadow: 0 0 8px rgba(52, 211, 153, 0.7);
    margin-right: 6px;
}
.sync-dot-warn {
    background: #FBBF24;
    box-shadow: 0 0 8px rgba(251, 191, 36, 0.7);
}
.sb-chip-wrap {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
    margin-top: 7px;
}
.sb-chip {
    background: rgba(244, 63, 94, 0.14);
    color: #FDA4AF;
    border: 1px solid rgba(251, 113, 133, 0.3);
    font-size: 0.71rem;
    font-weight: 600;
    padding: 2px 8px;
    border-radius: 999px;
}

/* Command-Center Hero Banner */
.hero-card {
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.88) 0%, rgba(15, 23, 42, 0.65) 55%, rgba(12, 74, 110, 0.45) 100%);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border-radius: 20px;
    padding: 26px 30px 22px 30px;
    margin-bottom: 18px;
    position: relative;
    overflow: hidden;
    border: 1px solid rgba(148, 163, 184, 0.18);
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35), inset 0 1px 0 rgba(255, 255, 255, 0.08);
}
.hero-glow {
    position: absolute;
    top: -80px;
    right: -50px;
    width: 360px;
    height: 360px;
    border-radius: 50%;
    filter: blur(70px);
    pointer-events: none;
}
.hero-top {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    flex-wrap: wrap;
    gap: 16px;
    position: relative;
    z-index: 1;
}
.hero-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    color: #38BDF8;
    margin-bottom: 6px;
}
.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.95rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    line-height: 1.12;
    background: linear-gradient(135deg, #FFFFFF 0%, #E2E8F0 60%, #7DD3FC 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
}
.hero-sub {
    color: #94A3B8;
    font-size: 0.9rem;
    margin-top: 6px;
}
@keyframes pulseRing {
    0%   { box-shadow: 0 0 0 0 rgba(251, 113, 133, 0.65); }
    70%  { box-shadow: 0 0 0 9px rgba(251, 113, 133, 0); }
    100% { box-shadow: 0 0 0 0 rgba(251, 113, 133, 0); }
}
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 9px;
    padding: 8px 16px;
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #FFFFFF;
    backdrop-filter: blur(12px);
    white-space: nowrap;
}
.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    animation: pulseRing 2.2s infinite;
}
.hero-headline {
    margin-top: 16px;
    padding-top: 14px;
    border-top: 1px solid rgba(148, 163, 184, 0.14);
    font-size: 0.94rem;
    color: #E2E8F0;
    line-height: 1.55;
    position: relative;
    z-index: 1;
}

/* Bento KPI Strip */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 18px;
}
.kpi-card {
    background: rgba(15, 23, 42, 0.72);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 16px;
    padding: 16px 18px;
    position: relative;
    overflow: hidden;
    box-shadow: 0 6px 20px rgba(0, 0, 0, 0.22), inset 0 1px 0 rgba(255, 255, 255, 0.05);
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}
.kpi-card:hover {
    transform: translateY(-2px);
    border-color: rgba(56, 189, 248, 0.35);
    box-shadow: 0 12px 28px rgba(0, 0, 0, 0.32);
}
.kpi-accent-bar {
    position: absolute;
    top: 0;
    left: 0;
    right: 0;
    height: 2.5px;
    opacity: 0.85;
}
.kpi-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #94A3B8;
    margin-bottom: 7px;
}
.kpi-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.55rem;
    font-weight: 700;
    color: #F8FAFC;
    line-height: 1.15;
}
.kpi-sub {
    margin-top: 8px;
    font-size: 0.74rem;
    color: #94A3B8;
    display: flex;
    align-items: center;
    gap: 6px;
    flex-wrap: wrap;
}

/* Glowing Semantic Badges */
.badge {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 0.69rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}
.badge-rose  { background: rgba(244, 63, 94, 0.16); color: #FDA4AF; border: 1px solid rgba(251, 113, 133, 0.32); }
.badge-amber { background: rgba(245, 158, 11, 0.16); color: #FCD34D; border: 1px solid rgba(251, 191, 36, 0.32); }
.badge-sky   { background: rgba(56, 189, 248, 0.16); color: #7DD3FC; border: 1px solid rgba(56, 189, 248, 0.32); }
.badge-green { background: rgba(16, 185, 129, 0.16); color: #6EE7B7; border: 1px solid rgba(52, 211, 153, 0.32); }
.badge-slate { background: rgba(148, 163, 184, 0.14); color: #CBD5E1; border: 1px solid rgba(148, 163, 184, 0.25); }
.badge-violet{ background: rgba(139, 92, 246, 0.16); color: #C4B5FD; border: 1px solid rgba(167, 139, 250, 0.32); }

/* Page Header & Callouts */
.page-header {
    margin-top: 6px;
    margin-bottom: 14px;
}
.page-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.45rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0 0 3px 0;
    letter-spacing: -0.025em;
}
.page-desc {
    font-size: 0.89rem;
    color: #94A3B8;
    margin: 0;
}

.callout {
    background: rgba(15, 23, 42, 0.72);
    backdrop-filter: blur(14px);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-left: 3.5px solid #38BDF8;
    border-radius: 14px;
    padding: 14px 18px;
    margin-bottom: 16px;
    font-size: 0.89rem;
    line-height: 1.58;
    color: #CBD5E1;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
}
.callout-title {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 0.86rem;
    color: #F8FAFC;
    margin-bottom: 4px;
    letter-spacing: 0.01em;
}
.callout-warn  { border-left-color: #FBBF24; background: rgba(245, 158, 11, 0.06); }
.callout-rose  { border-left-color: #FB7185; background: rgba(244, 63, 94, 0.06); }
.callout-green { border-left-color: #34D399; background: rgba(16, 185, 129, 0.06); }

/* Frosted Glass Bordered Containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(15, 23, 42, 0.65);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border-radius: 16px !important;
    border: 1px solid rgba(148, 163, 184, 0.15) !important;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.24), inset 0 1px 0 rgba(255, 255, 255, 0.05);
    padding: 6px 8px;
}

/* Native st.metric styling */
[data-testid="stMetric"] {
    background: rgba(30, 41, 59, 0.55);
    border: 1px solid rgba(148, 163, 184, 0.14);
    border-radius: 12px;
    padding: 12px 14px;
}
[data-testid="stMetricLabel"] p {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
}
[data-testid="stMetricValue"] {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.42rem;
    font-weight: 700;
    color: #F8FAFC;
}

/* Card Header */
.card-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.03rem;
    font-weight: 700;
    color: #F8FAFC;
    margin: 0 0 2px 0;
}
.card-sub {
    font-size: 0.8rem;
    color: #94A3B8;
    margin: 0 0 10px 0;
}

/* Event Grid Card Header */
.ev-card-head {
    display: flex;
    justify-content: space-between;
    align-items: flex-start;
    gap: 8px;
    margin-bottom: 6px;
}
.ev-card-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.02rem;
    font-weight: 700;
    color: #F8FAFC;
    line-height: 1.2;
}
.ev-card-meta {
    display: flex;
    gap: 5px;
    flex-wrap: wrap;
    margin-top: 5px;
    margin-bottom: 4px;
}

/* Risk Progress Card */
.risk-card {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.15);
    border-radius: 14px;
    padding: 14px 16px;
}
.risk-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 6px;
}
.risk-name {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
}
.risk-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.45rem;
    font-weight: 700;
    color: #F8FAFC;
}
.risk-track {
    height: 6px;
    background: rgba(148, 163, 184, 0.14);
    border-radius: 999px;
    overflow: hidden;
    margin-top: 8px;
}
.risk-fill {
    height: 100%;
    border-radius: 999px;
}

/* Buttons */
.stButton button, .stDownloadButton button {
    border-radius: 10px;
    font-weight: 600;
    font-size: 0.83rem;
    background: rgba(30, 41, 59, 0.7);
    border: 1px solid rgba(148, 163, 184, 0.22);
    color: #F8FAFC;
    transition: all 0.18s ease;
}
.stButton button:hover, .stDownloadButton button:hover {
    border-color: #38BDF8;
    background: rgba(56, 189, 248, 0.15);
    color: #7DD3FC;
}

/* Clean Inline Footer */
.app-footer {
    margin-top: 2.5rem;
    padding-top: 1rem;
    border-top: 1px solid rgba(148, 163, 184, 0.14);
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    font-size: 0.79rem;
    color: #64748B;
}
.app-footer a {
    color: #38BDF8;
    font-weight: 600;
    text-decoration: none;
}
.app-footer a:hover {
    color: #7DD3FC;
    text-decoration: underline;
}

/* Smooth Staggered Landing Entrance Animations */
@keyframes fadeUpIn {
    0% {
        opacity: 0;
        transform: translateY(16px);
        filter: blur(4px);
    }
    100% {
        opacity: 1;
        transform: translateY(0);
        filter: blur(0);
    }
}
@keyframes heroGlowDrift {
    0%, 100% { transform: translate(0px, 0px) scale(1); opacity: 0.9; }
    50%      { transform: translate(-22px, 14px) scale(1.08); opacity: 1; }
}
@keyframes heroSheen {
    0%   { transform: translateX(-120%) skewX(-20deg); opacity: 0; }
    30%  { opacity: 0.45; }
    100% { transform: translateX(220%) skewX(-20deg); opacity: 0; }
}
.hero-card {
    animation: fadeUpIn 0.65s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.hero-card::after {
    content: "";
    position: absolute;
    top: 0;
    left: 0;
    width: 45%;
    height: 100%;
    background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.08), transparent);
    pointer-events: none;
    animation: heroSheen 1.6s cubic-bezier(0.22, 1, 0.36, 1) 0.25s 1 both;
}
.hero-glow {
    animation: heroGlowDrift 10s ease-in-out infinite;
}
.kpi-card {
    animation: fadeUpIn 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.kpi-card:nth-child(1) { animation-delay: 0.06s; }
.kpi-card:nth-child(2) { animation-delay: 0.12s; }
.kpi-card:nth-child(3) { animation-delay: 0.18s; }
.kpi-card:nth-child(4) { animation-delay: 0.24s; }
.kpi-card:nth-child(5) { animation-delay: 0.30s; }
.page-header {
    animation: fadeUpIn 0.55s cubic-bezier(0.22, 1, 0.36, 1) 0.18s both;
}
[data-testid="stVerticalBlockBorderWrapper"] {
    animation: fadeUpIn 0.6s cubic-bezier(0.22, 1, 0.36, 1) 0.24s both;
    transition: border-color 0.22s ease, box-shadow 0.22s ease;
}
[data-testid="stVerticalBlockBorderWrapper"]:hover {
    border-color: rgba(56, 189, 248, 0.28) !important;
}
@media (prefers-reduced-motion: reduce) {
    .hero-card, .hero-card::after, .hero-glow, .kpi-card, .page-header,
    [data-testid="stVerticalBlockBorderWrapper"], .status-dot {
        animation: none !important;
        transition: none !important;
    }
}

/* Scrollbar */
::-webkit-scrollbar { width: 7px; height: 7px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: rgba(148, 163, 184, 0.28); border-radius: 999px; }
::-webkit-scrollbar-thumb:hover { background: rgba(148, 163, 184, 0.5); }

@media (max-width: 1080px) {
    .kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
@media (max-width: 680px) {
    .block-container { padding-left: 0.85rem; padding-right: 0.85rem; }
    .hero-card { padding: 20px 18px; border-radius: 16px; }
    .hero-title { font-size: 1.48rem; }
    .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .kpi-value { font-size: 1.3rem; }
}
</style>
""",
    unsafe_allow_html=True,
)


_LIGHT_OVERRIDE_CSS = """
<style>
.stApp {
    background-color: #F4F7FB !important;
    background-image:
        radial-gradient(at 8% 4%, rgba(14, 165, 233, 0.10) 0px, transparent 48%),
        radial-gradient(at 92% 10%, rgba(244, 63, 94, 0.07) 0px, transparent 42%),
        radial-gradient(at 50% 96%, rgba(99, 102, 241, 0.06) 0px, transparent 50%) !important;
}
html, body, [class*="css"], h1, h2, h3, h4, .page-title, .card-title, .ev-card-title, .kpi-value, .risk-val, .callout-title {
    color: #0F172A !important;
}
.page-desc, .card-sub, .kpi-label, .kpi-sub, .risk-name, .sb-row {
    color: #475569 !important;
}
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, rgba(255, 255, 255, 0.96) 0%, rgba(248, 250, 252, 0.98) 100%) !important;
    border-right: 1px solid #E2E8F0 !important;
}
.sb-brand-title {
    background: linear-gradient(135deg, #0F172A 0%, #0284C7 100%) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
}
.sb-card, .kpi-card, .callout, .risk-card, [data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(255, 255, 255, 0.86) !important;
    border-color: #E2E8F0 !important;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.05) !important;
}
.sb-row strong { color: #0F172A !important; }
.callout { color: #334155 !important; }
.callout-warn { background: #FFFBEB !important; }
.callout-rose { background: #FFF1F2 !important; }
.callout-green { background: #ECFDF5 !important; }
[data-testid="stMetric"] {
    background: #F8FAFC !important;
    border-color: #E2E8F0 !important;
}
[data-testid="stMetricLabel"] p { color: #64748B !important; }
[data-testid="stMetricValue"] { color: #0F172A !important; }
.badge-rose  { background: #FFF1F2 !important; color: #BE123C !important; border-color: #FECDD3 !important; }
.badge-amber { background: #FFFBEB !important; color: #B45309 !important; border-color: #FDE68A !important; }
.badge-sky   { background: #F0F9FF !important; color: #0369A1 !important; border-color: #BAE6FD !important; }
.badge-green { background: #ECFDF5 !important; color: #047857 !important; border-color: #A7F3D0 !important; }
.badge-slate { background: #F1F5F9 !important; color: #475569 !important; border-color: #CBD5E1 !important; }
.badge-violet{ background: #F5F3FF !important; color: #6D28D9 !important; border-color: #DDD6FE !important; }
.sb-chip     { background: #FFF1F2 !important; color: #BE123C !important; border-color: #FECDD3 !important; }
.stButton button, .stDownloadButton button {
    background: #FFFFFF !important;
    border-color: #CBD5E1 !important;
    color: #0F172A !important;
}
.stButton button:hover, .stDownloadButton button:hover {
    border-color: #0284C7 !important;
    background: #F0F9FF !important;
    color: #0369A1 !important;
}
.app-footer { border-top-color: #E2E8F0 !important; color: #64748B !important; }
.app-footer a { color: #0284C7 !important; }
</style>
"""
_DARK_WIDGET_CSS = """
<style>
/* Ensure native Streamlit widgets stay dark even when OS/browser is in Light mode */
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
    color: #94A3B8 !important;
}
[data-testid="stPopover"] button, [data-testid="stPopoverButton"] {
    background: rgba(30, 41, 59, 0.78) !important;
    border: 1px solid rgba(148, 163, 184, 0.24) !important;
    color: #F8FAFC !important;
}
[data-testid="stPopover"] button:hover {
    border-color: #38BDF8 !important;
    color: #7DD3FC !important;
}
[data-testid="stButtonGroup"] button {
    background: rgba(15, 23, 42, 0.85) !important;
    border-color: rgba(148, 163, 184, 0.22) !important;
    color: #CBD5E1 !important;
}
[data-testid="stButtonGroup"] button[aria-pressed="true"],
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] {
    background: rgba(56, 189, 248, 0.22) !important;
    border-color: #38BDF8 !important;
    color: #FFFFFF !important;
}
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stMultiSelect"] div[data-baseweb="select"] > div,
[data-testid="stTextInput"] input {
    background-color: rgba(15, 23, 42, 0.85) !important;
    border-color: rgba(148, 163, 184, 0.22) !important;
    color: #F8FAFC !important;
}
[data-testid="stExpander"] details {
    background: rgba(15, 23, 42, 0.65) !important;
    border: 1px solid rgba(148, 163, 184, 0.16) !important;
    border-radius: 12px !important;
}
[data-testid="stExpander"] summary, [data-testid="stExpander"] summary p {
    color: #E2E8F0 !important;
}
[data-testid="stRadio"] label, [data-testid="stToggle"] label,
[data-testid="stWidgetLabel"] p {
    color: #CBD5E1 !important;
}
iframe[title*="option_menu"] {
    background: transparent !important;
    border-radius: 12px !important;
}
</style>
"""
if IS_DARK:
    st.markdown(_DARK_WIDGET_CSS, unsafe_allow_html=True)
else:
    st.markdown(_LIGHT_OVERRIDE_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# UI helper components
# --------------------------------------------------------------------------- #
def render_chart(fig: go.Figure) -> None:
    """Render Plotly figure using our exact Dark/Light template without Streamlit bg override."""
    fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"displayModeBar": False})
def _short(name: str) -> str:
    return name.replace(" District", "")


def _risk_color(val: float) -> tuple[str, str]:
    if pd.isna(val):
        return "#94A3B8", "badge-slate"
    if val >= 65:
        return "#FB7185", "badge-rose"
    if val >= 40:
        return "#FBBF24", "badge-amber"
    if val >= 20:
        return "#38BDF8", "badge-sky"
    return "#34D399", "badge-green"


def _event_intensity(peak_oni: float) -> tuple[str, str]:
    if peak_oni >= 2.0:
        return "Super", "badge-rose"
    if peak_oni >= 1.5:
        return "Strong", "badge-amber"
    if peak_oni >= 1.0:
        return "Moderate", "badge-sky"
    return "Weak", "badge-slate"


def ui_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="page-header">
            <div class="page-title">{html.escape(title)}</div>
            <div class="page-desc">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def ui_callout(title: str, body_html: str, tone: str = "info") -> None:
    cls = {
        "info": "callout",
        "warn": "callout callout-warn",
        "rose": "callout callout-rose",
        "green": "callout callout-green",
    }.get(tone, "callout")
    st.markdown(
        f'<div class="{cls}"><div class="callout-title">{html.escape(title)}</div>{body_html}</div>',
        unsafe_allow_html=True,
    )


def ui_card_header(title: str, subtitle: str = "") -> None:
    sub_html = f'<div class="card-sub">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="card-title">{html.escape(title)}</div>{sub_html}', unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Historical vs Current Event Spatial Anomaly Helper
# --------------------------------------------------------------------------- #
def compute_event_district_anomalies(
    panel_df: pd.DataFrame,
    y0: int,
    y1: int,
    window: str,
) -> pd.DataFrame:
    """Compute district-level % rainfall anomaly vs climatology for one El Niño event."""
    clim = panel_df.groupby(["region", "month"])["precip"].mean().rename("clim")
    df = panel_df.merge(clim, on=["region", "month"], how="left")

    if window == "SIM":
        sub = df[(df["year"] == y0) & (df["month"].isin([10, 11]))]
    elif window == "FIM":
        sub = df[(df["year"] == y1) & (df["month"].isin([3, 4]))]
    else:
        # Full peak El Niño window: Oct Y0 through Apr Y1
        sub = df[
            ((df["year"] == y0) & (df["month"].isin([10, 11, 12])))
            | ((df["year"] == y1) & (df["month"].isin([1, 2, 3, 4])))
        ]

    if sub.empty:
        return pd.DataFrame(columns=["region", "name", "anom_pct", "precip_mm"])

    agg = sub.groupby("region", as_index=False).agg(precip_mm=("precip", "sum"), clim_mm=("clim", "sum"))
    agg["anom_pct"] = np.where(agg["clim_mm"] > 0, 100.0 * (agg["precip_mm"] - agg["clim_mm"]) / agg["clim_mm"], np.nan)
    agg["name"] = agg["region"].map(_short)
    return agg[["region", "name", "anom_pct", "precip_mm"]]


def compute_current_district_anomalies(panel_df: pd.DataFrame, lookback_months: int = 6) -> tuple[pd.DataFrame, str]:
    """Compute district-level % rainfall anomaly for the latest N months of CHIRPS."""
    clim = panel_df.groupby(["region", "month"])["precip"].mean().rename("clim")
    df = panel_df.merge(clim, on=["region", "month"], how="left")
    max_d = df["date"].max()
    start_d = max_d - pd.DateOffset(months=lookback_months - 1)
    sub = df[df["date"] >= start_d]
    agg = sub.groupby("region", as_index=False).agg(precip_mm=("precip", "sum"), clim_mm=("clim", "sum"))
    agg["anom_pct"] = np.where(agg["clim_mm"] > 0, 100.0 * (agg["precip_mm"] - agg["clim_mm"]) / agg["clim_mm"], np.nan)
    agg["name"] = agg["region"].map(_short)
    label = f"{start_d:%b %Y} – {max_d:%b %Y}"
    return agg[["region", "name", "anom_pct", "precip_mm"]], label


def _interpolate_wind_grid(ocean_grid: pd.DataFrame, n_grid: int) -> pd.DataFrame:
    """Bilinearly upsample the 6x6 Open-Meteo wind grid to an N x N synoptic field."""
    from scipy.interpolate import RegularGridInterpolator

    sub = ocean_grid.dropna(subset=["lat", "lon", "wind_max_kmh", "wind_dir_deg"])
    lats = np.sort(sub["lat"].unique())
    lons = np.sort(sub["lon"].unique())
    if len(lats) < 2 or len(lons) < 2:
        return sub

    piv_w = sub.pivot(index="lat", columns="lon", values="wind_max_kmh").reindex(index=lats, columns=lons).to_numpy(dtype=float)
    piv_d = sub.pivot(index="lat", columns="lon", values="wind_dir_deg").reindex(index=lats, columns=lons).to_numpy(dtype=float)
    piv_g = sub.pivot(index="lat", columns="lon", values="gust_max_kmh").reindex(index=lats, columns=lons).to_numpy(dtype=float)

    flow_rad = np.deg2rad((piv_d + 180.0) % 360.0)
    u = piv_w * np.sin(flow_rad)
    v = piv_w * np.cos(flow_rad)

    interp_u = RegularGridInterpolator((lats, lons), u, bounds_error=False, fill_value=None)
    interp_v = RegularGridInterpolator((lats, lons), v, bounds_error=False, fill_value=None)
    interp_g = RegularGridInterpolator((lats, lons), np.nan_to_num(piv_g, nan=piv_w), bounds_error=False, fill_value=None)

    new_lats = np.linspace(lats.min(), lats.max(), n_grid)
    new_lons = np.linspace(lons.min(), lons.max(), n_grid)
    glat, glon = np.meshgrid(new_lats, new_lons, indexing="ij")
    pts = np.column_stack([glat.ravel(), glon.ravel()])

    ui = interp_u(pts)
    vi = interp_v(pts)
    gi = interp_g(pts)
    spd = np.hypot(ui, vi)
    flow_deg = (np.rad2deg(np.arctan2(ui, vi)) + 360.0) % 360.0
    from_deg = (flow_deg + 180.0) % 360.0
    dirs = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]
    cards = [dirs[int((d + 22.5) // 45) % 8] for d in from_deg]

    return pd.DataFrame(
        dict(
            lat=glat.ravel(),
            lon=glon.ravel(),
            wind_max_kmh=np.round(spd, 1),
            gust_max_kmh=np.round(gi, 1),
            wind_dir_deg=np.round(from_deg, 0),
            wind_dir_card=cards,
        )
    )


def make_wind_flow_map(
    lw_df: pd.DataFrame,
    geojson: dict,
    ocean_grid: pd.DataFrame | None = None,
    height: int = 340,
    zoom: float = 5.6,
    density: int = 8,
) -> go.Figure:
    """Sri Lanka wind-speed choropleth with thin, zoom-adaptive synoptic wind arrows.

    Arrow count increases with ``density`` and arrow length scales inversely with
    ``zoom`` so vectors stay sleek and legible at every zoom level.
    """
    df = lw_df.dropna(subset=["lat", "lon", "wind_max_kmh", "wind_dir_deg"]).copy()
    fig = px.choropleth_map(
        df,
        geojson=geojson,
        locations="region",
        featureidkey="properties.shapeName",
        color="wind_max_kmh",
        color_continuous_scale="Teal" if IS_DARK else "YlGnBu",
        range_color=(5, max(35.0, float(df["wind_max_kmh"].max()) if len(df) else 35.0)),
        map_style=MAP_STYLE,
        zoom=zoom,
        center=dict(lat=7.85, lon=80.72),
        opacity=0.66,
        hover_name="name",
        height=height,
        hover_data={
            "wind_max_kmh": ":.1f",
            "gust_max_kmh": ":.1f",
            "wind_dir_card": True,
            "region": False,
        },
        labels={
            "wind_max_kmh": "Wind (km/h)",
            "gust_max_kmh": "Gust (km/h)",
            "wind_dir_card": "From",
        },
    )

    # Scale arrow geographic length inversely with map zoom so pixel size stays sleek
    zoom_scale = 2.0 ** (5.6 - zoom)
    base_len = 0.14 * zoom_scale
    scale_len = 0.17 * zoom_scale

    field_df = _interpolate_wind_grid(ocean_grid, density) if (ocean_grid is not None and not ocean_grid.empty) else df
    sub = field_df.dropna(subset=["lat", "lon", "wind_max_kmh", "wind_dir_deg"])
    max_w = max(float(sub["wind_max_kmh"].max()), 1.0) if len(sub) else 1.0

    s_lat: list[float | None] = []
    s_lon: list[float | None] = []
    h_lat: list[float | None] = []
    h_lon: list[float | None] = []

    for _, r in sub.iterrows():
        lat0, lon0 = float(r["lat"]), float(r["lon"])
        w = float(r["wind_max_kmh"])
        flow_rad = np.deg2rad((float(r["wind_dir_deg"]) + 180.0) % 360.0)
        length = base_len + scale_len * min(1.0, w / max_w)
        dlat = length * np.cos(flow_rad)
        dlon = length * np.sin(flow_rad)

        tail_lat, tail_lon = lat0 - 0.42 * dlat, lon0 - 0.42 * dlon
        tip_lat, tip_lon = lat0 + 0.58 * dlat, lon0 + 0.58 * dlon
        s_lat.extend([tail_lat, tip_lat, None])
        s_lon.extend([tail_lon, tip_lon, None])

        barb_len = length * 0.28
        for side in (-1, 1):
            ang = flow_rad + np.pi + side * np.deg2rad(23.0)
            h_lat.extend([tip_lat, tip_lat + barb_len * np.cos(ang), None])
            h_lon.extend([tip_lon, tip_lon + barb_len * np.sin(ang), None])

    arrow_color = "#7DD3FC" if IS_DARK else "#0369A1"
    fig.add_trace(
        go.Scattermap(
            lat=s_lat, lon=s_lon, mode="lines",
            line=dict(color=arrow_color, width=1.15), opacity=0.90,
            hoverinfo="skip", showlegend=False,
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=h_lat, lon=h_lon, mode="lines",
            line=dict(color=arrow_color, width=1.15), opacity=0.90,
            hoverinfo="skip", showlegend=False,
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=sub["lat"], lon=sub["lon"], mode="markers",
            marker=dict(size=5, color=arrow_color, opacity=0.01),
            customdata=sub[["wind_max_kmh", "gust_max_kmh", "wind_dir_card"]].values,
            hovertemplate="<b>Wind Vector (%{lat:.1f}°N, %{lon:.1f}°E)</b><br>"
            "Wind: %{customdata[0]:.1f} km/h<br>Gust: %{customdata[1]:.1f} km/h<br>"
            "From: %{customdata[2]}<extra></extra>",
            showlegend=False,
        )
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        coloraxis_colorbar=dict(
            title="km/h",
            thickness=9,
            len=0.72,
            tickfont=dict(size=10, color="#94A3B8"),
            title_font=dict(size=10, color="#94A3B8"),
        ),
    )
    return fig


def make_mini_choropleth(df_anom: pd.DataFrame, geojson: dict, height: int = 330) -> go.Figure:
    fig = px.choropleth_map(
        df_anom,
        geojson=geojson,
        locations="region",
        featureidkey="properties.shapeName",
        color="anom_pct",
        color_continuous_scale="RdBu",
        range_color=(-60, 60),
        map_style=MAP_STYLE,
        zoom=5.75,
        center=dict(lat=7.85, lon=80.72),
        opacity=0.88,
        hover_name="name",
        height=height,
        hover_data={"anom_pct": ":+.1f", "precip_mm": ":.0f", "region": False},
        labels={"anom_pct": "Anomaly %", "precip_mm": "Total rain (mm)"},
    )
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        coloraxis_colorbar=dict(
            title="%",
            thickness=10,
            len=0.72,
            tickfont=dict(size=10, color="#94A3B8"),
            title_font=dict(size=10, color="#94A3B8"),
        ),
    )
    return fig


# --------------------------------------------------------------------------- #
# Cached data loaders (unchanged scientific pipeline)
# --------------------------------------------------------------------------- #
@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_enso():
    oni = enso.fetch_oni()
    soi = enso.fetch_soi()
    nino34 = enso.fetch_nino34()
    return oni, enso.assess_status(oni), official.fetch_cpc_outlook(), soi, nino34


@st.cache_data(ttl=24 * 3600, show_spinner=False)
def load_core():
    """Unified 25-district CHIRPS analysis used across every view."""
    onim = enso.monthly_oni(enso.fetch_oni())
    dm, geojson, dmeta = districts.district_monthly()
    panel = analysis.build_panel(dm.drop(columns=["n_cells"]), onim)
    comp = analysis.elnino_composite(panel)
    lag = analysis.lag_analysis(panel)
    spil = spi.district_spi(dm[["region", "date", "precip"]])
    spi_cur = spi.current_spi(spil)
    imp = impacts.region_impacts(comp, current_spi=spi_cur, meta=dmeta)
    en_spi3 = spi.elnino_spi(spil, onim, scale=3)
    table = report.assemble_table(imp, comp, spi_cur)
    ev = events.classify_flavour(events.detect_events(onim), events.fetch_nino_indices())
    dev = events.developing_composite(panel, ev)
    flav = events.flavour_composite(panel, ev, "SIM", 0)
    dmi = iod.fetch_dmi()
    iod_an = iod.analyze(panel, dmi)
    return dict(
        geojson=geojson,
        meta=dmeta,
        panel=panel,
        comp=comp,
        lag=lag,
        imp=imp,
        cells=dm.groupby("region")["n_cells"].first(),
        span=(dm["date"].min(), dm["date"].max()),
        spi_cur=spi_cur,
        en_spi3=en_spi3,
        table=table,
        summary=impacts.national_summary(imp),
        events=ev,
        dev=dev,
        flavour=flav,
        dmi=dmi,
        iod=iod_an,
    )


@st.cache_data(ttl=14 * 24 * 3600, show_spinner=False)
def load_vegetation(name: str, lat: float, lon: float):
    ndvi = vegetation.fetch_ndvi(name, lat, lon)
    if ndvi.empty:
        return None, None
    vci = vegetation.add_vci(ndvi)
    comp = vegetation.enso_composite(vci, enso.monthly_oni(enso.fetch_oni()))
    return vci, comp


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def load_live_weather(meta: dict):
    return live_weather.fetch_district_forecast(meta, days=14)


@st.cache_data(ttl=3 * 3600, show_spinner=False)
def load_ocean_wind():
    return live_weather.fetch_ocean_wind_grid()


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def load_mjo():
    return mjo.fetch_mjo()


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def load_nino_boxes():
    return events.fetch_nino_indices()


@st.cache_data(show_spinner=False)
def _report_bytes(table, headline, summary):
    return report.to_csv(table), report.to_pdf(table, headline, summary)


# --------------------------------------------------------------------------- #
# Cinematic Full-Screen Pre-Loader Splash (first load & live refresh)
# --------------------------------------------------------------------------- #
_SPLASH_HTML = """
<style>
@keyframes spinSlow { to { transform: rotate(360deg); } }
@keyframes spinRev  { to { transform: rotate(-360deg); } }
@keyframes corePulse {
    0%, 100% { transform: scale(0.92); box-shadow: 0 0 24px rgba(56,189,248,0.55); }
    50%      { transform: scale(1.12); box-shadow: 0 0 42px rgba(251,113,133,0.75); }
}
@keyframes barSlide {
    0%   { transform: translateX(-100%); }
    100% { transform: translateX(260%); }
}
.enso-splash {
    position: fixed;
    inset: 0;
    z-index: 99999;
    background: #070B14;
    background-image:
        radial-gradient(circle at 30% 25%, rgba(14, 165, 233, 0.20), transparent 45%),
        radial-gradient(circle at 72% 70%, rgba(244, 63, 94, 0.16), transparent 45%);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    gap: 18px;
    font-family: 'Inter', sans-serif;
    color: #F8FAFC;
}
.splash-orbit {
    position: relative;
    width: 104px;
    height: 104px;
    display: flex;
    align-items: center;
    justify-content: center;
}
.splash-ring-1 {
    position: absolute;
    inset: 0;
    border-radius: 50%;
    border: 2px solid transparent;
    border-top-color: #38BDF8;
    border-right-color: rgba(56, 189, 248, 0.35);
    animation: spinSlow 1.9s linear infinite;
}
.splash-ring-2 {
    position: absolute;
    inset: 12px;
    border-radius: 50%;
    border: 2px solid transparent;
    border-bottom-color: #FB7185;
    border-left-color: rgba(251, 113, 133, 0.35);
    animation: spinRev 2.5s linear infinite;
}
.splash-core {
    width: 24px;
    height: 24px;
    border-radius: 50%;
    background: linear-gradient(135deg, #38BDF8 0%, #FB7185 100%);
    animation: corePulse 1.8s ease-in-out infinite;
}
.splash-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #38BDF8;
    font-weight: 600;
}
.splash-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.0rem;
    font-weight: 700;
    letter-spacing: -0.03em;
    background: linear-gradient(135deg, #FFFFFF 0%, #BAE6FD 55%, #FDA4AF 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-top: -8px;
}
.splash-bar {
    width: 240px;
    height: 3px;
    background: rgba(148, 163, 184, 0.18);
    border-radius: 999px;
    overflow: hidden;
    position: relative;
}
.splash-bar-fill {
    width: 42%;
    height: 100%;
    border-radius: 999px;
    background: linear-gradient(90deg, #38BDF8, #FB7185);
    animation: barSlide 1.35s ease-in-out infinite;
}
.splash-step {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: #94A3B8;
    letter-spacing: 0.02em;
}
</style>
<div class="enso-splash">
    <div class="splash-orbit">
        <div class="splash-ring-1"></div>
        <div class="splash-ring-2"></div>
        <div class="splash-core"></div>
    </div>
    <div class="splash-eyebrow">CLIMATE INTELLIGENCE</div>
    <div class="splash-title">El Niño × Sri Lanka</div>
    <div class="splash-bar"><div class="splash-bar-fill"></div></div>
    <div class="splash-step">{step_text}</div>
</div>
"""

_show_splash = not st.session_state.get("boot_done", False)
_splash = st.empty() if _show_splash else None
_boot_t0 = time.perf_counter()


def _set_splash(msg: str) -> None:
    if _splash is not None:
        _splash.markdown(_SPLASH_HTML.replace("{step_text}", html.escape(msg)), unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Load live data
# --------------------------------------------------------------------------- #
_set_splash("Syncing NOAA Pacific ONI, SOI & CPC Outlook…")
try:
    oni_df, status, cpc_outlook, soi_df, nino34_df = load_enso()
except Exception as exc:  # noqa: BLE001
    if _splash is not None:
        _splash.empty()
    st.error(f"Failed to load ENSO data (NOAA): {exc}")
    st.stop()

_set_splash("Computing 25-district CHIRPS satellite analysis…")
try:
    D = load_core()
except Exception as exc:  # noqa: BLE001
    if _splash is not None:
        _splash.empty()
    st.error(f"Could not build the district analysis: {exc}")
    st.stop()

panel, composite, lag_df = D["panel"], D["comp"], D["lag"]
imp, summary = D["imp"], D["summary"]
in_drought = int((D["spi_cur"]["SPI6"] < -1.0).sum())
_dmi_end = D["dmi"]["date"].max() if len(D["dmi"]) else None
_n34_end = nino34_df["date"].max() if len(nino34_df) else None
_soi_end = soi_df["date"].max() if len(soi_df) else None

_set_splash("Loading live wind, moisture & MJO telemetry…")
lw_sum, lw_daily = load_live_weather(D["meta"])
ocean_wind_df = load_ocean_wind()
mjo_df = load_mjo()
nino_boxes_df = load_nino_boxes()
_mjo_end = mjo_df["date"].max() if len(mjo_df) else None

if _splash is not None:
    # Ensure a smooth minimum display time (~1.1s) so the animation never flickers
    elapsed = time.perf_counter() - _boot_t0
    if elapsed < 1.1:
        time.sleep(1.1 - elapsed)
    _splash.empty()
    st.session_state["boot_done"] = True

_watch = cpc_outlook.get("status") if cpc_outlook.get("available") else ""
_is_developing = bool(status.developing_elnino and status.phase != "El Nino")
_phase_note = (_watch or "El Niño developing") if _is_developing else None
_theme_key = "Developing" if _is_developing else status.phase
accent, pill_bg, glow_rgba, pill_border = PHASE_THEME[_theme_key]
pill_label = "Developing El Niño" if _is_developing else PRETTY[status.phase]

# --------------------------------------------------------------------------- #
# Navigation & Glossary
# --------------------------------------------------------------------------- #
PAGES = [
    "Overview",
    "ENSO Status",
    "Live Forecast & Stress",
    "Event Map Grid",
    "Spatial Impact",
    "Districts",
    "Region Details",
    "Sector Impacts",
    "ENSO Events",
    "Ocean Drivers",
    "Emergency Contacts",
    "Methods",
]

PAGE_ICONS = [
    "house",
    "activity",
    "thermometer-sun",
    "grid-1x2",
    "map",
    "layers",
    "geo-alt",
    "bar-chart-line",
    "calendar-range",
    "water",
    "telephone-fill",
    "journal-text",
]

PAGE_INTRO = {
    "Overview": "Complete visual briefing: current El Niño state (growing or decaying), Sri Lanka impact map, and live wind & moisture outlook.",
    "ENSO Status": "Long-term tropical Pacific history (ONI, SOI, Niño boxes), NOAA CPC consensus, and statistical outlook.",
    "Live Forecast & Stress": "Real-time 14-day Sri Lanka rainfall, wind, humidity, heat-index stress, and root-zone soil moisture (Open-Meteo).",
    "Event Map Grid": "Side-by-side spatial comparison of Sri Lanka's current rainfall anomaly against landmark historical El Niño events.",
    "Spatial Impact": "Geographic pattern of El Niño rainfall anomalies, sector exposure, and ONI-to-rainfall response lags.",
    "Districts": "25-district CHIRPS satellite rainfall, SPI drought index, MODIS vegetation health, and CSV/PDF reports.",
    "Region Details": "Deep dive into any individual district's seasonal El Niño signal, monthly rainfall shift, and drought state.",
    "Sector Impacts": "Comparative 0–100 heuristic exposure scores for drought, floods, agriculture, and hydropower across all 25 districts.",
    "ENSO Events": "Event-aligned developing-year rainfall response (Y0 → Y1) and Eastern- vs Central-Pacific flavour comparison.",
    "Ocean Drivers": "Disentangling Pacific ENSO, Indian Ocean Dipole (IOD), and Madden–Julian Oscillation (MJO) drivers.",
    "Emergency Contacts": "Official Sri Lanka disaster, weather, landslide, and flood response hotlines, addresses, and portals.",
    "Methods": "Data sources, statistical testing, key empirical findings, and transparent limitations.",
}

GLOSSARY = """
- **ENSO**: El Niño–Southern Oscillation, the tropical Pacific's warm (**El Niño**) / cool (**La Niña**) cycle.
- **ONI (Oceanic Niño Index)**: 3-month running mean SST anomaly in Niño-3.4 (°C). **≥ +0.5 °C** = El Niño; **≤ −0.5 °C** = La Niña.
- **SOI (Southern Oscillation Index)**: Atmospheric pressure difference between Tahiti and Darwin; negative values support El Niño.
- **IOD / DMI**: Indian Ocean Dipole (Dipole Mode Index). Positive IOD often coincides with wetter Oct–Nov rains.
- **Composite / Anomaly**: Average percentage departure from long-term normal across historical El Niño years.
- **p-value / q-value (FDR)**: Statistical significance; **q** is Benjamini–Hochberg adjusted across all 100 district × season tests.
- **CHIRPS**: UCSB satellite-plus-gauge rainfall (~5 km resolution, 1981–present).
- **SPI (3/6/12)**: Standardized Precipitation Index in σ-units; **< −1.0** signals drought, **> +1.0** signals wet conditions.
- **MODIS NDVI / VCI**: Satellite vegetation greenness; **VCI < 35** indicates agricultural vegetation stress.
- **Sri Lanka's 4 seasons**: *FIM* (Mar–Apr), *SWM / Yala* (May–Sep), *SIM* (Oct–Nov), *NEM / Maha* (Dec–Feb).
"""

# --------------------------------------------------------------------------- #
# Sidebar: Brand, Vertical Navigation, Live Sync Telemetry & Glossary
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown(
        """
        <div class="sb-brand">
            <div class="sb-brand-eyebrow">Climate Intelligence</div>
            <div class="sb-brand-title">El Niño × Sri Lanka</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if hasattr(st, "segmented_control"):
        st.segmented_control(
            "Appearance",
            ["Dark", "Auto", "Light"],
            default=THEME_MODE,
            key="theme_mode",
            label_visibility="collapsed",
        )
    else:
        st.radio(
            "Appearance",
            ["Dark", "Auto", "Light"],
            index=["Dark", "Auto", "Light"].index(THEME_MODE),
            key="theme_mode",
            horizontal=True,
            label_visibility="collapsed",
        )

    _nav_bg = "#0F172A" if IS_DARK else "#FFFFFF"
    _nav_text = "#94A3B8" if IS_DARK else "#475569"
    _nav_hover = "#1E293B" if IS_DARK else "#F1F5F9"
    _nav_sel_bg = "#0C4A6E" if IS_DARK else "#E0F2FE"
    _nav_sel_fg = "#E0F2FE" if IS_DARK else "#0369A1"
    _nav_sel_bd = "1px solid #38BDF8" if IS_DARK else "1px solid #BAE6FD"
    _nav_bd = "1px solid rgba(148, 163, 184, 0.16)" if IS_DARK else "1px solid #E2E8F0"

    page = option_menu(
        None,
        PAGES,
        icons=PAGE_ICONS,
        default_index=0,
        styles={
            "container": {
                "padding": "6px",
                "background-color": _nav_bg,
                "border-radius": "12px",
                "border": _nav_bd,
                "margin": "0px",
            },
            "icon": {"color": "#64748B", "font-size": "14px"},
            "nav-link": {
                "font-size": "13.5px",
                "font-weight": "500",
                "color": _nav_text,
                "border-radius": "9px",
                "padding": "8px 12px",
                "margin": "2px 0px",
                "--hover-color": _nav_hover,
            },
            "nav-link-selected": {
                "background-color": _nav_sel_bg,
                "color": _nav_sel_fg,
                "font-weight": "700",
                "border": _nav_sel_bd,
            },
        },
    )
    page = st.session_state.get("nav_override", page)

    st.markdown('<div class="sb-section-label">Live Data Sync</div>', unsafe_allow_html=True)
    cpc_dot = "sync-dot" if cpc_outlook.get("available") else "sync-dot sync-dot-warn"
    cpc_lbl = _watch or ("Synced" if cpc_outlook.get("available") else "Offline")
    dmi_lbl = f"{_dmi_end:%b %Y}" if _dmi_end is not None else "n/a"
    n34_lbl = f"{_n34_end:%b %Y}" if _n34_end is not None else "n/a"
    soi_lbl = f"{_soi_end:%b %Y}" if _soi_end is not None else "n/a"
    om_dot = "sync-dot" if not lw_sum.empty else "sync-dot sync-dot-warn"
    om_lbl = "14d Live" if not lw_sum.empty else "Offline"
    mjo_dot = "sync-dot" if _mjo_end is not None else "sync-dot sync-dot-warn"
    mjo_lbl = f"{_mjo_end:%b %Y}" if _mjo_end is not None else "n/a"

    st.markdown(
        f"""
        <div class="sb-card">
            <div class="sb-row"><span><span class="sync-dot"></span>NOAA ONI</span><strong>{status.latest_date:%b %Y}</strong></div>
            <div class="sb-row"><span><span class="sync-dot"></span>Niño 3.4</span><strong>{n34_lbl}</strong></div>
            <div class="sb-row"><span><span class="sync-dot"></span>NOAA SOI</span><strong>{soi_lbl}</strong></div>
            <div class="sb-row"><span><span class="{cpc_dot}"></span>CPC Outlook</span><strong>{html.escape(cpc_lbl[:16])}</strong></div>
            <div class="sb-row"><span><span class="sync-dot"></span>CHIRPS Rain</span><strong>{D['span'][1]:%b %Y}</strong></div>
            <div class="sb-row"><span><span class="sync-dot"></span>IOD (DMI)</span><strong>{dmi_lbl}</strong></div>
            <div class="sb-row"><span><span class="{mjo_dot}"></span>NOAA MJO</span><strong>{mjo_lbl}</strong></div>
            <div class="sb-row"><span><span class="{om_dot}"></span>Open-Meteo</span><strong>{om_lbl}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sb-section-label">Top Exposure</div>', unsafe_allow_html=True)
    top_chips = "".join(
        f'<span class="sb-chip">{html.escape(_short(r))}</span>'
        for r in summary["top_risk_regions"]
    )
    st.markdown(
        f"""
        <div class="sb-card">
            <div class="sb-row"><span>Drought (SPI-6 &lt; −1)</span><strong>{in_drought} / 25</strong></div>
            <div class="sb-chip-wrap">{top_chips}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sb-section-label">Emergency Hotlines (SL)</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="sb-card" style="border-left: 3px solid #FB7185;">
            <div class="sb-row"><span>DMC Disaster (24/7)</span><strong><a href="tel:117" style="color:#FB7185;text-decoration:none;">117</a></strong></div>
            <div class="sb-row"><span>Suwa Seriya Ambulance</span><strong><a href="tel:1990" style="color:#38BDF8;text-decoration:none;">1990</a></strong></div>
            <div class="sb-row"><span>Police / Fire</span><strong>119 · 110</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
    if hasattr(st, "popover"):
        with st.popover("Glossary & Terms", use_container_width=True):
            st.markdown(GLOSSARY)
    else:
        with st.expander("Glossary & Terms"):
            st.markdown(GLOSSARY)

    if st.button("Refresh live feeds", use_container_width=True):
        cache.clear_live_feeds()
        st.cache_data.clear()
        st.session_state["boot_done"] = False
        st.rerun()

# --------------------------------------------------------------------------- #
# Command-Center Hero Banner + Bento KPI Strip
# --------------------------------------------------------------------------- #
st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-glow" style="background: {glow_rgba};"></div>
        <div class="hero-top">
            <div>
                <div class="hero-eyebrow">LIVE ENSO TELEMETRY · CHIRPS {D['span'][0]:%Y}–{D['span'][1]:%b %Y} · 25 DISTRICTS</div>
                <div class="hero-title">El Niño × Sri Lanka Impact Intelligence</div>
                <div class="hero-sub">Real-time Pacific ocean tracking, satellite rainfall composites, and district-level risk diagnostics.</div>
            </div>
            <div class="status-pill" style="background: {pill_bg}; border: 1px solid {pill_border};">
                <span class="status-dot" style="background: {accent};"></span>
                <span>{html.escape(pill_label)}</span>
            </div>
        </div>
        <div class="hero-headline">{html.escape(status.headline)}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not soi_df.empty:
    latest_soi = soi_df.iloc[-1]
    soi_val = f"{latest_soi['soi']:+.1f}"
    soi_sub = f"{latest_soi['date']:%b %Y} · {'El Niño-leaning' if latest_soi['soi'] < -0.5 else 'Neutral/cool'}"
    soi_badge = "badge-rose" if latest_soi["soi"] < -0.5 else "badge-slate"
    soi_bar = "#FB7185" if latest_soi["soi"] < -0.5 else "#38BDF8"
else:
    soi_val, soi_sub, soi_badge, soi_bar = "N/A", "Atmospheric ENSO", "badge-slate", "#64748B"

trend_dir = "Warming" if status.trend_per_season > 0 else "Cooling"
trend_badge = "badge-rose" if status.trend_per_season > 0 else "badge-sky"
trend_bar = "#FB7185" if status.trend_per_season > 0 else "#38BDF8"
phase_badge_cls = (
    "badge-amber" if _is_developing else
    "badge-rose" if status.phase == "El Nino" else
    "badge-sky" if status.phase == "La Nina" else "badge-slate"
)
phase_sub_txt = _phase_note if _phase_note else "Observed ONI state"
risk_hex, risk_badge_cls = _risk_color(summary["overall"])

st.markdown(
    f"""
    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-accent-bar" style="background: linear-gradient(90deg, {accent}, transparent);"></div>
            <div class="kpi-label">Current ONI</div>
            <div class="kpi-value">{status.latest_oni:+.2f} °C</div>
            <div class="kpi-sub"><span class="badge badge-slate">{status.latest_date:%b %Y}</span><span>NOAA CPC</span></div>
        </div>
        <div class="kpi-card">
            <div class="kpi-accent-bar" style="background: linear-gradient(90deg, {soi_bar}, transparent);"></div>
            <div class="kpi-label">Latest SOI</div>
            <div class="kpi-value">{soi_val}</div>
            <div class="kpi-sub"><span class="badge {soi_badge}">{html.escape(soi_sub)}</span></div>
        </div>
        <div class="kpi-card">
            <div class="kpi-accent-bar" style="background: linear-gradient(90deg, {trend_bar}, transparent);"></div>
            <div class="kpi-label">ONI Trend</div>
            <div class="kpi-value">{status.trend_per_season:+.2f} <span style="font-size:0.78rem;color:#94A3B8;">/seas</span></div>
            <div class="kpi-sub"><span class="badge {trend_badge}">{trend_dir}</span></div>
        </div>
        <div class="kpi-card">
            <div class="kpi-accent-bar" style="background: linear-gradient(90deg, {accent}, transparent);"></div>
            <div class="kpi-label">Observed Phase</div>
            <div class="kpi-value" style="font-family:'Space Grotesk',sans-serif;">{html.escape(PRETTY[status.phase])}</div>
            <div class="kpi-sub"><span class="badge {phase_badge_cls}">{html.escape(phase_sub_txt)}</span></div>
        </div>
        <div class="kpi-card">
            <div class="kpi-accent-bar" style="background: linear-gradient(90deg, {risk_hex}, transparent);"></div>
            <div class="kpi-label">National Impact</div>
            <div class="kpi-value" style="color:{risk_hex};">{summary['overall']:.0f}<span style="font-size:0.85rem;color:#64748B;"> /100</span></div>
            <div class="kpi-sub"><span class="badge {risk_badge_cls}">{in_drought}/25 in drought</span></div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =========================================================================== #
# PAGE 0 (HOME): Executive Visual Overview — Growth/Decay, Map, Wind & Moisture
# =========================================================================== #
if page == "Overview":
    ui_page_header("Sri Lanka El Niño Briefing — At a Glance", PAGE_INTRO[page])
    fc_home = forecast.enso_forecast(enso.monthly_oni(oni_df))

    # Determine growth / peak / decay state cleanly from recent ONI slope + forecast
    if status.trend_per_season > 0.08:
        traj_lbl, traj_cls, traj_hex = "GROWING / WARMING", "badge-rose", "#FB7185"
    elif status.trend_per_season < -0.08:
        traj_lbl, traj_cls, traj_hex = "DECAYING / COOLING", "badge-sky", "#38BDF8"
    else:
        traj_lbl, traj_cls, traj_hex = "STEADY / NEAR PEAK", "badge-amber", "#FBBF24"

    # --- ROW 1: Growth/Decay Gauge + 24-Month Zoomed Trajectory ---
    r1_l, r1_r = st.columns([1.05, 1.95])
    with r1_l:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="ev-card-head">
                    <div>
                        <div class="card-title">ENSO Intensity &amp; Momentum</div>
                        <div class="card-sub">Current ONI thermometer &amp; growth state</div>
                    </div>
                    <span class="badge {traj_cls}">{traj_lbl}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            fig_g = go.Figure(
                go.Indicator(
                    mode="gauge+number+delta",
                    value=float(status.latest_oni),
                    number={"suffix": " °C", "valueformat": "+.2f", "font": {"size": 34, "family": "JetBrains Mono, monospace", "color": LINE_MAIN}},
                    delta={
                        "reference": float(oni_df.iloc[-2]["oni"]) if len(oni_df) >= 2 else 0.0,
                        "valueformat": "+.2f",
                        "increasing": {"color": "#FB7185"},
                        "decreasing": {"color": "#38BDF8"},
                    },
                    gauge={
                        "axis": {"range": [-2.5, 2.5], "tickwidth": 1, "tickcolor": "#64748B", "tickfont": {"size": 10, "color": "#94A3B8"}},
                        "bar": {"color": traj_hex, "thickness": 0.28},
                        "bgcolor": "rgba(15, 23, 42, 0.5)",
                        "borderwidth": 1,
                        "bordercolor": "rgba(148, 163, 184, 0.18)",
                        "steps": [
                            {"range": [-2.5, -0.5], "color": "rgba(56, 189, 248, 0.20)"},
                            {"range": [-0.5, 0.5], "color": "rgba(148, 163, 184, 0.14)"},
                            {"range": [0.5, 1.5], "color": "rgba(251, 191, 36, 0.22)"},
                            {"range": [1.5, 2.5], "color": "rgba(251, 113, 133, 0.28)"},
                        ],
                        "threshold": {"line": {"color": "#FB7185", "width": 2.5}, "thickness": 0.8, "value": 0.5},
                    },
                )
            )
            fig_g.update_layout(height=250, margin=dict(l=18, r=18, t=22, b=10))
            st.plotly_chart(fig_g, use_container_width=True, theme=None, config={"displayModeBar": False})
            st.caption(
                f"Trend: **{status.trend_per_season:+.2f} °C/season** · "
                f"Threshold: **+0.5 °C** = El Niño · **+1.5 °C** = Strong."
            )

    with r1_r:
        with st.container(border=True):
            ui_card_header(
                "How It's Evolving — 24-Month Growth / Decay & 6-Month Forecast",
                "Zoomed view of recent ONI & raw Niño 3.4 momentum with projected path (95% confidence band).",
            )
            cut24 = oni_df["date"].max() - pd.DateOffset(months=24)
            h24 = oni_df[oni_df["date"] >= cut24]
            n34_24 = nino34_df[nino34_df["date"] >= cut24]

            fig_ev = go.Figure()
            fig_ev.add_hrect(y0=ONI_ELNINO, y1=3.0, fillcolor="#FB7185", opacity=0.07, line_width=0)
            fig_ev.add_hrect(y0=-3.0, y1=ONI_LANINA, fillcolor="#38BDF8", opacity=0.07, line_width=0)
            fig_ev.add_hline(y=ONI_ELNINO, line_dash="dot", line_color="#FB7185", line_width=1.2,
                             annotation_text="El Niño (+0.5 °C)", annotation_font=dict(size=10.5, color="#FDA4AF"))
            fig_ev.add_hline(y=0, line_color="rgba(148,163,184,0.3)", line_width=1)
            fig_ev.add_trace(
                go.Scatter(
                    x=n34_24["date"], y=n34_24["nino34"], mode="lines+markers",
                    name="Monthly Niño 3.4 (Raw)", line=dict(color="#64748B", width=1.4), marker=dict(size=4),
                )
            )
            fig_ev.add_trace(
                go.Scatter(
                    x=h24["date"], y=h24["oni"], mode="lines+markers",
                    name="Observed ONI", line=dict(color=LINE_MAIN, width=3), marker=dict(size=5.5),
                )
            )
            last_pt = oni_df.iloc[-1]
            if not fc_home.empty:
                fx = [last_pt["date"]] + list(fc_home["date"])
                fig_ev.add_trace(
                    go.Scatter(
                        x=fx + fx[::-1],
                        y=[last_pt["oni"]] + list(fc_home["upper"]) + ([last_pt["oni"]] + list(fc_home["lower"]))[::-1],
                        fill="toself", fillcolor="rgba(251, 113, 133, 0.16)", line=dict(width=0),
                        hoverinfo="skip", name="95% range",
                    )
                )
                fig_ev.add_trace(
                    go.Scatter(
                        x=fx, y=[last_pt["oni"]] + list(fc_home["oni"]), mode="lines+markers",
                        name="Projected trajectory", line=dict(color="#FB7185", dash="dash", width=2.4), marker=dict(size=6),
                    )
                )
            fig_ev.update_layout(height=285, yaxis_title="SST anomaly (°C)", hovermode="x unified")
            st.plotly_chart(fig_ev, use_container_width=True, theme=None, config={"displayModeBar": False})

    # --- ROW 2: Sri Lanka Current Situation Map + Sector & Forecast Summary ---
    r2_l, r2_r = st.columns([1.25, 1.75])
    with r2_l:
        with st.container(border=True):
            cur_anom_df, cur_span_lbl = compute_current_district_anomalies(panel, lookback_months=6)
            mean_cur = float(cur_anom_df["anom_pct"].mean()) if len(cur_anom_df) else 0.0
            st.markdown(
                f"""
                <div class="ev-card-head">
                    <div>
                        <div class="card-title">Sri Lanka Live Rainfall Anomaly</div>
                        <div class="card-sub">CHIRPS satellite · {html.escape(cur_span_lbl)} (% vs normal)</div>
                    </div>
                    <span class="badge {'badge-sky' if mean_cur >= 0 else 'badge-rose'}">Mean {mean_cur:+.0f}%</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if D.get("geojson") is not None and not cur_anom_df.empty:
                fig_home_map = make_mini_choropleth(cur_anom_df, D["geojson"], height=370)
                st.plotly_chart(fig_home_map, use_container_width=True, theme=None, config={"displayModeBar": False})

    with r2_r:
        with st.container(border=True):
            ui_card_header(
                "Sri Lanka Sector Exposure & Seasonal Outlook",
                "National average indicative risk (0–100) and next-season ENSO probabilities.",
            )
            sec_df = pd.DataFrame([
                {"Sector": "Drought & Water", "Score": summary["drought"], "Color": "#FBBF24"},
                {"Sector": "Agriculture (Paddy/Tea)", "Score": summary["agriculture"], "Color": "#34D399"},
                {"Sector": "Flood & Landslide", "Score": summary["flood"], "Color": "#38BDF8"},
                {"Sector": "Hydropower", "Score": summary["hydropower"], "Color": "#A78BFA"},
            ]).sort_values("Score", ascending=True)
            fig_sec = go.Figure(
                go.Bar(
                    x=sec_df["Score"], y=sec_df["Sector"], orientation="h",
                    marker_color=sec_df["Color"],
                    text=[f"{v:.0f}/100" for v in sec_df["Score"]],
                    textposition="outside",
                )
            )
            fig_sec.update_layout(
                height=180, xaxis=dict(range=[0, 112], title=""), yaxis=dict(title=""),
                showlegend=False, margin=dict(t=6, b=8, l=6, r=24),
            )
            st.plotly_chart(fig_sec, use_container_width=True, theme=None, config={"displayModeBar": False})

            if not fc_home.empty:
                prob_h = fc_home.head(6).melt(
                    id_vars=["seas", "date"],
                    value_vars=["p_elnino", "p_neutral", "p_lanina"],
                    var_name="phase", value_name="prob",
                )
                prob_h["phase"] = prob_h["phase"].map({"p_elnino": "El Niño", "p_neutral": "Neutral", "p_lanina": "La Niña"})
                prob_h["label"] = prob_h["seas"] + " " + prob_h["date"].dt.strftime("%y")
                fig_ph = px.bar(
                    prob_h, x="label", y="prob", color="phase", height=185,
                    color_discrete_map={"El Niño": "#FB7185", "Neutral": "#64748B", "La Niña": "#38BDF8"},
                    labels=dict(prob="Prob.", label="", phase=""),
                )
                fig_ph.update_layout(barmode="stack", yaxis_tickformat=".0%", yaxis_range=[0, 1], margin=dict(t=26, b=4))
                st.plotly_chart(fig_ph, use_container_width=True, theme=None, config={"displayModeBar": False})

    # --- ROW 3: What Happens to Wind & Moisture (Live Graphics + El Niño Dynamics) ---
    st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
    ui_callout(
        "What El Niño Does to Sri Lanka's Wind & Moisture",
        "<b>Wind Dynamics:</b> El Niño weakens the Pacific Walker circulation and shifts Indian Ocean low-level convergence — "
        "intensifying moist easterly/convergent winds and squally gusts during <b>Oct–Nov (SIM)</b>, while weakening normal "
        "moist convective inflow during <b>Mar–Apr (FIM)</b>.<br>"
        "<b>Moisture Dynamics:</b> Atmospheric humidity and soil moisture surge in the south-west &amp; highlands during Oct–Nov "
        "(raising flood/landslide risk), then drop sharply across the dry zone and hill country in Mar–Apr as evapotranspiration "
        "(ET₀) outpaces rainfall.",
        tone="info",
    )

    if not lw_sum.empty:
        w_l, w_r = st.columns(2)
        with w_l:
            with st.container(border=True):
                dom_dir_mode = lw_sum["wind_dir_card"].mode().iloc[0] if len(lw_sum["wind_dir_card"].dropna()) else "—"
                max_gust = float(lw_sum["gust_max_kmh"].max())
                windiest = lw_sum.loc[lw_sum["gust_max_kmh"].idxmax(), "name"]
                ui_card_header(
                    "Live Sri Lanka Wind Flow Map (Next 7 Days)",
                    f"Thin synoptic arrows (blowing from {dom_dir_mode}) · Peak gusts {max_gust:.0f} km/h ({windiest}).",
                )
                wind_zoom_lvl = (
                    st.segmented_control(
                        "Wind zoom & arrow density",
                        ["Regional", "Island", "Close-Up"],
                        default="Regional",
                        key="home_wind_zoom",
                        label_visibility="collapsed",
                    )
                    if hasattr(st, "segmented_control")
                    else st.radio("Wind zoom", ["Regional", "Island", "Close-Up"], horizontal=True, key="home_wind_zoom", label_visibility="collapsed")
                )
                _wz_cfg = {"Regional": (5.5, 8), "Island": (6.4, 12), "Close-Up": (7.3, 16)}
                _wz, _wd = _wz_cfg.get(wind_zoom_lvl or "Regional", (5.5, 8))
                if D.get("geojson") is not None:
                    fig_wind = make_wind_flow_map(lw_sum, D["geojson"], ocean_grid=ocean_wind_df, height=330, zoom=_wz, density=_wd)
                    st.plotly_chart(fig_wind, use_container_width=True, theme=None, config={"displayModeBar": False})
                wm1, wm2, wm3 = st.columns(3)
                wm1.metric("Dominant From", dom_dir_mode)
                wm2.metric("Mean Max Wind", f"{lw_sum['wind_max_kmh'].mean():.1f} km/h")
                wm3.metric("Peak Gust (7d)", f"{max_gust:.0f} km/h")

        with w_r:
            with st.container(border=True):
                mean_rh = float(lw_sum["rh_mean_pct"].mean())
                mean_sm = float(lw_sum["soil_moisture_pct"].mean())
                mean_wb = float(lw_sum["water_balance_7d_mm"].mean())
                ui_card_header(
                    "Live Atmospheric & Soil Moisture by Climatic Zone",
                    f"Island mean: {mean_rh:.0f}% Relative Humidity · {mean_sm:.0f}% Root-Zone Soil Moisture.",
                )
                z_df = lw_sum.copy()
                z_df["Macro Zone"] = z_df["zone"].apply(
                    lambda z: "Central Highlands" if "highland" in z.lower() else "Wet Zone" if "wet" in z.lower() else "Dry Zone"
                )
                z_agg = z_df.groupby("Macro Zone", as_index=False).agg(
                    rh=("rh_mean_pct", "mean"),
                    sm=("soil_moisture_pct", "mean"),
                    wb=("water_balance_7d_mm", "mean"),
                )
                z_melt = z_agg.melt(
                    id_vars="Macro Zone", value_vars=["rh", "sm"],
                    var_name="Metric", value_name="Percent",
                )
                z_melt["Metric"] = z_melt["Metric"].map({"rh": "Relative Humidity (%)", "sm": "Root-Zone Soil Moisture (%)"})
                fig_moist = px.bar(
                    z_melt, x="Macro Zone", y="Percent", color="Metric", barmode="group",
                    height=310,
                    color_discrete_map={"Relative Humidity (%)": "#38BDF8", "Root-Zone Soil Moisture (%)": "#34D399"},
                    text_auto=".0f",
                    labels=dict(Percent="%", Metric="", **{"Macro Zone": ""}),
                )
                fig_moist.update_layout(yaxis_range=[0, 105], margin=dict(t=28, b=10))
                st.plotly_chart(fig_moist, use_container_width=True, theme=None, config={"displayModeBar": False})
                mm1, mm2, mm3 = st.columns(3)
                mm1.metric("Avg Humidity", f"{mean_rh:.0f}%")
                mm2.metric("Avg Soil Moisture", f"{mean_sm:.0f}%")
                mm3.metric("7d Rain − ET₀", f"{mean_wb:+.0f} mm")

    # Compact Emergency Quick-Strip at bottom of Home Page
    st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
    ui_callout(
        "Sri Lanka Weather & Disaster Emergency Contacts",
        "<b>Disaster Management Centre (DMC):</b> <a href='tel:117' style='color:#FB7185;font-weight:700;'>117</a> (24/7) · "
        "<b>Dept. of Meteorology:</b> <a href='tel:+94112686686' style='color:#38BDF8;'>+94 11 268 6686</a> (<a href='https://meteo.gov.lk' target='_blank' style='color:#38BDF8;'>meteo.gov.lk</a>) · "
        "<b>NBRO Landslides:</b> +94 11 258 8946 · <b>Irrigation Dept.:</b> +94 11 258 1162 · "
        "<b>Ambulance:</b> 1990 · <b>Police:</b> 119. "
        "See the <b>Emergency Contacts</b> tab for full addresses and portals.",
        tone="rose",
    )


# =========================================================================== #
# PAGE 1: ENSO Status
# =========================================================================== #
elif page == "ENSO Status":
    ui_page_header("ENSO Status & Near-Term Outlook", PAGE_INTRO[page])
    fc = forecast.enso_forecast(enso.monthly_oni(oni_df))

    with st.container(border=True):
        h_left, h_right = st.columns([3, 1.3])
        with h_left:
            ui_card_header(
                "Oceanic Niño Index (ONI) — History & Projection",
                "3-month smoothed ONI vs raw monthly Niño 3.4 SST anomaly with 95% statistical projection band.",
            )
        with h_right:
            max_yrs = int((oni_df["date"].max() - oni_df["date"].min()).days / 365)
            yrs = st.slider("History (years)", 5, max_yrs, 25, label_visibility="collapsed")

        cut = oni_df["date"].max() - pd.DateOffset(years=yrs)
        h = oni_df[oni_df["date"] >= cut]
        n34 = nino34_df[nino34_df["date"] >= cut]

        fig = go.Figure()
        fig.add_hrect(y0=ONI_ELNINO, y1=3.5, fillcolor="#FB7185", opacity=0.07, line_width=0)
        fig.add_hrect(y0=-3.5, y1=ONI_LANINA, fillcolor="#38BDF8", opacity=0.07, line_width=0)
        fig.add_hline(
            y=ONI_ELNINO, line_dash="dot", line_color="#FB7185", line_width=1.2,
            annotation_text="El Niño (+0.5 °C)", annotation_font=dict(size=11, color="#FDA4AF"),
        )
        fig.add_hline(
            y=ONI_LANINA, line_dash="dot", line_color="#38BDF8", line_width=1.2,
            annotation_text="La Niña (−0.5 °C)", annotation_font=dict(size=11, color="#7DD3FC"),
        )
        fig.add_trace(
            go.Scatter(
                x=n34["date"], y=n34["nino34"], mode="lines", name="Monthly Niño 3.4 (Raw)",
                line=dict(color="#64748B", width=1.3), opacity=0.75,
            )
        )
        fig.add_trace(
            go.Scatter(
                x=h["date"], y=h["oni"], mode="lines", name="ONI (3-mo smooth)",
                line=dict(color=LINE_MAIN, width=2.8),
            )
        )
        last = oni_df.iloc[-1]
        if not fc.empty:
            fx = [last["date"]] + list(fc["date"])
            fig.add_trace(
                go.Scatter(
                    x=fx + fx[::-1],
                    y=[last["oni"]] + list(fc["upper"]) + ([last["oni"]] + list(fc["lower"]))[::-1],
                    fill="toself", fillcolor="rgba(251, 113, 133, 0.16)", line=dict(width=0),
                    hoverinfo="skip", name="95% range",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=fx, y=[last["oni"]] + list(fc["oni"]), mode="lines+markers",
                    name="Statistical forecast", line=dict(color="#FB7185", dash="dash", width=2.3),
                    marker=dict(size=5.5),
                )
            )
        fig.update_layout(height=410, yaxis_title="SST anomaly (°C)", hovermode="x unified")
        st.plotly_chart(fig, use_container_width=True, theme=None, config={"displayModeBar": False})

    c_off, c_stat = st.columns(2)
    with c_off:
        if cpc_outlook.get("available"):
            prob_txt = " · ".join(f"<b>{p}%</b> El Niño in {html.escape(per)}" for p, per in cpc_outlook["probs"][:2])
            syn = html.escape(cpc_outlook.get("synopsis") or "")
            status_tag = f" · {html.escape(cpc_outlook['status'])}" if cpc_outlook.get("status") else ""
            body = syn + (f"<br><br><b>Headline probabilities:</b> {prob_txt}." if prob_txt else "")
            ui_callout(f"Official NOAA CPC Outlook{status_tag}", body, tone="info")
        else:
            ui_callout(
                "Official NOAA CPC Outlook",
                "Live CPC synopsis is currently unavailable; consult the "
                "<a href='https://iri.columbia.edu/our-expertise/climate/forecasts/enso/current/' target='_blank' style='color:#38BDF8;'>NOAA CPC / IRI portal</a>.",
                tone="info",
            )

    with c_stat:
        if not fc.empty:
            peak = fc.loc[fc["oni"].idxmax()]
            near = fc.iloc[min(2, len(fc) - 1)]
            off_bit = ""
            if cpc_outlook.get("available") and cpc_outlook.get("probs"):
                p0 = cpc_outlook["probs"][0]
                off_bit = f" (NOAA CPC: <b>{p0[0]}%</b> for {html.escape(p0[1])})"
            ui_callout(
                "In-House Model & Sri Lanka Implication",
                f"Projected peak ONI around <b>{peak['oni']:+.2f} °C</b> in <b>{peak['seas']} {peak['date']:%Y}</b>, "
                f"with <b>{near['p_elnino']:.0%}</b> El Niño probability by {near['seas']} {near['date']:%Y}{off_bit}. "
                "For Sri Lanka, this favours a <b>wetter, flood-prone Oct–Nov</b> and a <b>drier following Mar–Apr</b>.",
                tone="rose" if status.phase == "El Nino" else "warn" if _is_developing else "green",
            )

    if not fc.empty:
        with st.container(border=True):
            ui_card_header("Seasonal ENSO Phase Probabilities (Statistical Model)", forecast.headline(fc))
            prob = fc.melt(
                id_vars=["seas", "date"],
                value_vars=["p_elnino", "p_neutral", "p_lanina"],
                var_name="phase", value_name="prob",
            )
            prob["phase"] = prob["phase"].map({"p_elnino": "El Niño", "p_neutral": "Neutral", "p_lanina": "La Niña"})
            prob["label"] = prob["seas"] + " " + prob["date"].dt.strftime("%Y")
            figp = px.bar(
                prob, x="label", y="prob", color="phase", height=300,
                color_discrete_map={"El Niño": "#FB7185", "Neutral": "#64748B", "La Niña": "#38BDF8"},
                labels=dict(prob="Probability", label="", phase=""),
            )
            figp.update_layout(barmode="stack", yaxis_tickformat=".0%", yaxis_range=[0, 1])
            st.plotly_chart(figp, use_container_width=True, theme=None, config={"displayModeBar": False})

    # Live Equatorial Pacific Niño Boxes (Niño 4 -> Niño 3.4 -> Niño 3)
    if not nino_boxes_df.empty:
        latest_nb = nino_boxes_df.iloc[-1]
        with st.container(border=True):
            ui_card_header(
                f"Equatorial Pacific Thermal Profile ({latest_nb['date']:%b %Y})",
                "Live NOAA CPC SST anomalies across the three canonical Niño monitoring boxes (West → East).",
            )
            p_left, p_right = st.columns([1.7, 1])
            with p_left:
                # Geographic scatter/box visualization of the equatorial Pacific Niño regions
                boxes = [
                    dict(name="Niño 4 (Central-West)", lon=185, lat=0, val=float(latest_nb["nino4"]),
                         lons=[160, 210, 210, 160, 160], lats=[-5, -5, 5, 5, -5]),
                    dict(name="Niño 3.4 (Core ONI)", lon=215, lat=0, val=float(latest_nb["nino34"]),
                         lons=[190, 240, 240, 190, 190], lats=[-5, -5, 5, 5, -5]),
                    dict(name="Niño 3 (Eastern Pacific)", lon=240, lat=0, val=float(latest_nb["nino3"]),
                         lons=[210, 270, 270, 210, 210], lats=[-5, -5, 5, 5, -5]),
                ]
                fig_pac = go.Figure()
                for bx in boxes:
                    c = "#FB7185" if bx["val"] >= 0.5 else "#38BDF8" if bx["val"] <= -0.5 else "#94A3B8"
                    fill_rgba = (
                        "rgba(251, 113, 133, 0.24)" if bx["val"] >= 0.5
                        else "rgba(56, 189, 248, 0.24)" if bx["val"] <= -0.5
                        else "rgba(148, 163, 184, 0.20)"
                    )
                    fig_pac.add_trace(
                        go.Scattergeo(
                            lon=bx["lons"], lat=bx["lats"], mode="lines", fill="toself",
                            fillcolor=fill_rgba, line=dict(color=c, width=2),
                            name=f"{bx['name']}: {bx['val']:+.2f} °C",
                            hovertemplate=f"<b>{bx['name']}</b><br>SST Anomaly: {bx['val']:+.2f} °C<extra></extra>",
                        )
                    )
                    fig_pac.add_trace(
                        go.Scattergeo(
                            lon=[bx["lon"]], lat=[bx["lat"] + (1.8 if "3.4" in bx["name"] else -1.8)],
                            mode="text", text=[f"<b>{bx['val']:+.2f}°C</b>"],
                            textfont=dict(color="#F8FAFC", size=12), showlegend=False, hoverinfo="skip",
                        )
                    )
                fig_pac.update_geos(
                    projection_type="equirectangular",
                    lonaxis_range=[110, 290], lataxis_range=[-25, 25],
                    showland=True, landcolor=GEO_LAND, showocean=True, oceancolor=GEO_OCEAN,
                    showcoastlines=True, coastlinecolor="#475569", showcountries=False,
                    bgcolor="rgba(0,0,0,0)",
                )
                fig_pac.update_layout(height=270, margin=dict(l=0, r=0, t=28, b=0))
                st.plotly_chart(fig_pac, use_container_width=True, theme=None, config={"displayModeBar": False})

            with p_right:
                grad_df = pd.DataFrame([
                    {"Region": "Niño 4 (West)", "Anomaly": float(latest_nb["nino4"])},
                    {"Region": "Niño 3.4 (Core)", "Anomaly": float(latest_nb["nino34"])},
                    {"Region": "Niño 3 (East)", "Anomaly": float(latest_nb["nino3"])},
                ])
                grad_df["Color"] = grad_df["Anomaly"].apply(
                    lambda v: "#FB7185" if v >= 0.5 else "#38BDF8" if v <= -0.5 else "#94A3B8"
                )
                fig_gb = go.Figure(
                    go.Bar(
                        x=grad_df["Region"], y=grad_df["Anomaly"],
                        marker_color=grad_df["Color"],
                        text=[f"{v:+.2f}°C" for v in grad_df["Anomaly"]],
                        textposition="outside",
                    )
                )
                fig_gb.add_hline(y=0.5, line_dash="dot", line_color="#FB7185", line_width=1)
                fig_gb.add_hline(y=0, line_color="#64748B", line_width=1)
                fig_gb.update_layout(height=270, yaxis_title="SST anom (°C)", showlegend=False, margin=dict(t=24, b=10))
                st.plotly_chart(fig_gb, use_container_width=True, theme=None, config={"displayModeBar": False})

    with st.expander("Model notes & historical El Niño years in composite"):
        st.markdown(
            "The in-house forecast is a **month-conditioned persistence-plus-tendency model** computed live from "
            "the latest ONI. It is **not** a dynamical coupled-model simulation, and skill drops across the boreal-spring "
            "predictability barrier. For authoritative multi-model forecasts see the "
            "[NOAA CPC / IRI ENSO outlook](https://iri.columbia.edu/our-expertise/climate/forecasts/enso/current/)."
        )
        en_years = enso.elnino_event_years(oni_df)
        st.caption("El Niño years used in Sri Lanka impact composites: " + ", ".join(str(y) for y in en_years) + ".")


# =========================================================================== #
# PAGE 2: Live Forecast, Heat Stress & Soil Moisture (Open-Meteo)
# =========================================================================== #
elif page == "Live Forecast & Stress":
    ui_page_header("Live 14-Day Weather, Heat Stress & Soil Moisture", PAGE_INTRO[page])

    if lw_sum.empty or lw_daily.empty:
        st.warning("Live Open-Meteo forecast feed is currently unreachable. Click 'Refresh live feeds' in the sidebar to retry.")
    else:
        hottest = lw_sum.loc[lw_sum["heat_index_max_c"].idxmax()]
        wettest = lw_sum.loc[lw_sum["rain_7d_mm"].idxmax()]
        driest_sm = lw_sum.loc[lw_sum["soil_moisture_pct"].idxmin()]
        high_heat_cnt = int((lw_sum["heat_index_max_c"] >= 37.0).sum())

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Peak Heat Index (7d)", f"{hottest['heat_index_max_c']:.1f} °C", f"{hottest['name']} District")
        k2.metric("Wettest 7-Day Forecast", f"{wettest['rain_7d_mm']:.0f} mm", f"{wettest['name']} District")
        k3.metric("Driest Root-Zone Soil", f"{driest_sm['soil_moisture_pct']:.0f}%", f"{driest_sm['name']} (0–27 cm)")
        k4.metric("High Heat Stress (≥37 °C)", f"{high_heat_cnt} / 25", "Districts over next 7d")

        ui_callout(
            "Operational Ground-Truth Layer",
            f"Combines live <b>Open-Meteo 14-day forecasts</b> with <b>root-zone volumetric soil moisture (0–27 cm)</b> "
            f"and <b>FAO evapotranspiration (ET₀)</b> across all 25 districts. "
            f"Peak apparent temperature reaches <b>{hottest['heat_index_max_c']:.1f} °C</b> in <b>{html.escape(hottest['name'])}</b>; "
            f"highest 7-day rainfall is forecast in <b>{html.escape(wettest['name'])} ({wettest['rain_7d_mm']:.0f} mm)</b>.",
            tone="warn" if high_heat_cnt >= 8 else "info",
        )

        # Interactive 25-district Live Stress Map
        with st.container(border=True):
            mc_l, mc_r = st.columns([1.05, 2.2])
            with mc_l:
                ui_card_header("Live Stress Map Layer", "Real-time operational metrics across all 25 districts.")
                lw_layer = st.radio(
                    "Metric",
                    ["rain_7d_mm", "heat_index_max_c", "soil_moisture_pct", "rh_mean_pct", "wind_max_kmh", "water_balance_7d_mm"],
                    format_func=lambda k: {
                        "rain_7d_mm": "7-Day Forecast Rain (mm)",
                        "heat_index_max_c": "Peak Heat Index (°C)",
                        "soil_moisture_pct": "Root-Zone Soil Moisture (%)",
                        "rh_mean_pct": "Relative Humidity (%)",
                        "wind_max_kmh": "Peak Wind Speed (km/h)",
                        "water_balance_7d_mm": "7-Day Water Balance (Rain − ET₀)",
                    }[k],
                    label_visibility="collapsed",
                )
                layer_cfg = {
                    "rain_7d_mm": ("Blues", None, "7d Rain (mm)", False),
                    "heat_index_max_c": ("Inferno", (26, 44), "Heat Index (°C)", False),
                    "soil_moisture_pct": ("YlGnBu", (10, 50), "Soil Moisture (%)", True),
                    "rh_mean_pct": ("Teal", (50, 95), "Humidity (%)", False),
                    "wind_max_kmh": ("Plasma", (5, 45), "Wind (km/h)", False),
                    "water_balance_7d_mm": ("RdBu", (-40, 80), "Rain − ET₀ (mm)", True),
                }
                cmap_lw, rng_lw, clbl_lw, asc_top = layer_cfg[lw_layer]

                st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
                st.markdown("**Top 4 districts (alert watch)**")
                top_lw = lw_sum.sort_values(lw_layer, ascending=asc_top).head(4)
                for _, r in top_lw.iterrows():
                    st.markdown(
                        f"<div style='display:flex;justify-content:space-between;padding:7px 11px;"
                        f"background:{ROW_BG};border:1px solid rgba(148,163,184,0.18);border-radius:10px;margin-bottom:6px;font-size:0.84rem;'>"
                        f"<span><b style='color:{ROW_TEXT};'>{html.escape(r['name'])}</b> <span style='color:{ROW_MUTED};'>· {html.escape(r['zone'])}</span></span>"
                        f"<strong style='font-family:JetBrains Mono,monospace;color:#38BDF8;'>{r[lw_layer]:.1f}</strong></div>",
                        unsafe_allow_html=True,
                    )

            with mc_r:
                if D.get("geojson") is not None:
                    if lw_layer == "wind_max_kmh":
                        lw_wz = (
                            st.segmented_control(
                                "Zoom & arrow density",
                                ["Regional", "Island", "Close-Up"],
                                default="Island",
                                key="lw_wind_zoom",
                                label_visibility="collapsed",
                            )
                            if hasattr(st, "segmented_control")
                            else st.radio("Zoom", ["Regional", "Island", "Close-Up"], index=1, horizontal=True, key="lw_wind_zoom", label_visibility="collapsed")
                        )
                        _lz, _ld = {"Regional": (5.6, 8), "Island": (6.4, 12), "Close-Up": (7.4, 16)}.get(lw_wz or "Island", (6.4, 12))
                        fig_lw = make_wind_flow_map(lw_sum, D["geojson"], ocean_grid=ocean_wind_df, height=520, zoom=_lz, density=_ld)
                    else:
                        fig_lw = px.choropleth_map(
                            lw_sum, geojson=D["geojson"], locations="region", featureidkey="properties.shapeName",
                            color=lw_layer, color_continuous_scale=cmap_lw, range_color=rng_lw,
                            map_style=MAP_STYLE, zoom=6.4, center=dict(lat=7.85, lon=80.7),
                            opacity=0.88, hover_name="name", height=540,
                            hover_data={
                                "rain_7d_mm": ":.1f", "heat_index_max_c": ":.1f",
                                "soil_moisture_pct": ":.1f", "heat_status": True, "region": False,
                            },
                            labels={lw_layer: clbl_lw},
                        )
                        fig_lw.update_layout(margin=dict(l=0, r=0, t=0, b=0))
                    st.plotly_chart(fig_lw, use_container_width=True, theme=None, config={"displayModeBar": False})

        # 14-Day District Forecast Explorer
        with st.container(border=True):
            fc_h1, fc_h2 = st.columns([2.2, 1.2])
            with fc_h1:
                ui_card_header("14-Day District Outlook", "Daily forecast rainfall (bars) vs peak heat index (line) & soil moisture.")
            with fc_h2:
                dist_pick = st.selectbox("District", sorted(lw_sum["name"].tolist()), label_visibility="collapsed")

            sub_d = lw_daily[lw_daily["name"] == dist_pick].sort_values("date")
            fig_14 = go.Figure()
            fig_14.add_trace(
                go.Bar(
                    x=sub_d["date"], y=sub_d["precip_mm"], name="Daily Rain (mm)",
                    marker_color="rgba(56, 189, 248, 0.72)", yaxis="y",
                )
            )
            fig_14.add_trace(
                go.Scatter(
                    x=sub_d["date"], y=sub_d["heat_index_c"], name="Peak Heat Index (°C)",
                    mode="lines+markers", line=dict(color="#FB7185", width=2.5), marker=dict(size=6), yaxis="y2",
                )
            )
            fig_14.update_layout(
                height=340, hovermode="x unified",
                yaxis=dict(title="Rainfall (mm/day)", side="left"),
                yaxis2=dict(title="Heat Index (°C)", overlaying="y", side="right", showgrid=False),
            )
            st.plotly_chart(fig_14, use_container_width=True, theme=None, config={"displayModeBar": False})

        # Full 25-District Live Stress Table
        with st.container(border=True):
            ui_card_header("25-District Live Forecast & Moisture Table", "Sorted by Peak Heat Index (°C). Updated every 3 hours from Open-Meteo.")
            show_lw = lw_sum[
                ["name", "zone", "rain_7d_mm", "heat_index_max_c", "rh_mean_pct", "soil_moisture_pct", "wind_max_kmh", "wind_dir_card", "water_balance_7d_mm", "heat_status"]
            ].rename(
                columns={
                    "name": "District", "zone": "Zone", "rain_7d_mm": "7d Rain (mm)",
                    "heat_index_max_c": "Heat Index (°C)", "rh_mean_pct": "Humidity (%)",
                    "soil_moisture_pct": "Soil Moisture (%)", "wind_max_kmh": "Max Wind (km/h)",
                    "wind_dir_card": "Wind Dir", "water_balance_7d_mm": "7d Rain−ET₀", "heat_status": "Heat Stress",
                }
            ).sort_values("Heat Index (°C)", ascending=False)
            st.dataframe(show_lw, use_container_width=True, hide_index=True, height=420)


# =========================================================================== #
# PAGE 3: Historical El Niño vs Current Spatial Map Grid
# =========================================================================== #
elif page == "Event Map Grid":
    ui_page_header("Historical El Niño vs Current Spatial Map Grid", PAGE_INTRO[page])

    if D.get("geojson") is None:
        st.warning("District GeoJSON boundaries are unavailable.")
    else:
        ev_df = D["events"].copy()
        ev_df = ev_df[ev_df["y0"] >= D["span"][0].year].sort_values("y0", ascending=False).reset_index(drop=True)
        ev_df["label"] = ev_df["y0"].astype(str) + "–" + ev_df["y1"].astype(str).str[-2:]
        all_labels = ev_df["label"].tolist()

        # Default to landmark El Niño events (newest + super events)
        preferred = ["2023–24", "2015–16", "2009–10", "1997–98", "1982–83"]
        default_picks = [lbl for lbl in preferred if lbl in all_labels][:5]
        if len(default_picks) < 5:
            for lbl in all_labels:
                if lbl not in default_picks:
                    default_picks.append(lbl)
                if len(default_picks) >= 5:
                    break

        with st.container(border=True):
            ctrl1, ctrl2, ctrl3 = st.columns([1.4, 2.2, 0.8])
            with ctrl1:
                win_key = st.selectbox(
                    "Historical season window",
                    ["SIM", "FIM", "PEAK"],
                    format_func=lambda k: {
                        "SIM": "Oct–Nov · Flood Window (SIM)",
                        "FIM": "Mar–Apr · Drying Window (FIM)",
                        "PEAK": "Oct Y0 – Apr Y1 · Full Peak",
                    }[k],
                )
            with ctrl2:
                picked = st.multiselect(
                    "Past El Niño events to compare",
                    options=all_labels,
                    default=default_picks,
                )
            with ctrl3:
                n_cols = st.selectbox("Grid columns", [3, 2], index=0)

        ui_callout(
            "How to Read This Spatial Grid",
            "Every map uses the <b>exact same CHIRPS rainfall anomaly scale (−60% red = drier, +60% blue = wetter vs 1981–2026 normal)</b>. "
            "Card #1 shows Sri Lanka's <b>latest 6-month satellite rainfall anomaly</b> side-by-side with landmark historical El Niño events.",
            tone="info",
        )

        # Build list of map cards: Current card first + selected historical events
        cur_df, cur_span_lbl = compute_current_district_anomalies(panel, lookback_months=6)
        cards = [
            dict(
                is_current=True,
                title=f"Current View ({cur_span_lbl})",
                peak_oni=status.latest_oni,
                flavour=PRETTY[status.phase],
                df=cur_df,
                intensity=("LIVE", "badge-green"),
            )
        ]
        for lbl in picked:
            erow = ev_df[ev_df["label"] == lbl].iloc[0]
            edf = compute_event_district_anomalies(panel, int(erow["y0"]), int(erow["y1"]), win_key)
            if not edf.empty:
                cards.append(
                    dict(
                        is_current=False,
                        title=f"{lbl} El Niño",
                        peak_oni=float(erow["peak_oni"]),
                        flavour=str(erow["flavour"]),
                        df=edf,
                        intensity=_event_intensity(float(erow["peak_oni"])),
                    )
                )

        # Render responsive multi-column bento map grid
        map_h = 330 if n_cols == 3 else 410
        for row_start in range(0, len(cards), n_cols):
            cols = st.columns(n_cols)
            for col, card in zip(cols, cards[row_start : row_start + n_cols]):
                with col:
                    with st.container(border=True):
                        mean_anom = float(card["df"]["anom_pct"].mean())
                        anom_cls = "badge-sky" if mean_anom >= 0 else "badge-rose"
                        int_lbl, int_cls = card["intensity"]
                        oni_txt = f"ONI {card['peak_oni']:+.2f} °C" if card["is_current"] else f"Peak ONI {card['peak_oni']:+.2f} °C"
                        flav_cls = "badge-violet" if "Central" in card["flavour"] else "badge-slate"

                        st.markdown(
                            f"""
                            <div class="ev-card-head">
                                <div class="ev-card-title">{html.escape(card['title'])}</div>
                                <span class="badge {int_cls}">{html.escape(int_lbl)}</span>
                            </div>
                            <div class="ev-card-meta">
                                <span class="badge badge-slate">{oni_txt}</span>
                                <span class="badge {flav_cls}">{html.escape(card['flavour'])}</span>
                                <span class="badge {anom_cls}">Mean {mean_anom:+.0f}%</span>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        fig_m = make_mini_choropleth(card["df"], D["geojson"], height=map_h)
                        st.plotly_chart(fig_m, use_container_width=True, theme=None, config={"displayModeBar": False})


# =========================================================================== #
# PAGE 3: Spatial Impact
# =========================================================================== #
elif page == "Spatial Impact":
    ui_page_header("Spatial Impact Across Sri Lanka", PAGE_INTRO[page])

    _fim_sig = int(composite[(composite["season"] == "FIM") & (composite["significant"])].shape[0])
    _top = ", ".join(_short(r) for r in summary["top_risk_regions"])
    ui_callout(
        "Key Spatial Takeaway",
        f"El Niño's <b>March–April drying is statistically robust in {_fim_sig} of 25 districts</b> (FDR-corrected). "
        f"Overall adverse exposure peaks in <b>{html.escape(_top)}</b> (wet south-west & highlands), "
        "while the northern dry zone exhibits the deepest drought (SPI) response.",
        tone="info",
    )

    with st.expander("Note on heuristic sector-risk layers"):
        st.markdown(
            "The *rainfall* layers are empirically data-driven and FDR significance-tested. The *sector-risk* layers "
            "(drought / flood / agriculture / hydropower) are a **transparent heuristic** weighting significant signals "
            "by zone relevance — they are **not** calibrated against observed yields, floods, or reservoir levels."
        )

    with st.container(border=True):
        colA, colB = st.columns([1.05, 2.2])
        with colA:
            ui_card_header("Map Layer Controls", "Compare indicative 0–100 sector exposure across districts.")
            metric = st.selectbox(
                "Sector layer",
                ["overall", "drought", "flood", "agriculture", "hydropower"],
                format_func=lambda s: {
                    "overall": "Overall adverse risk",
                    "drought": "Drought / water-deficit risk",
                    "flood": "Flood & landslide risk",
                    "agriculture": "Agriculture (paddy / tea) risk",
                    "hydropower": "Water & hydropower risk",
                }[s],
            )
            use_choropleth = (
                st.toggle("District choropleth polygons", value=True)
                if D.get("geojson") is not None
                else False
            )

            top3 = imp.sort_values(metric, ascending=False).head(4)
            st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
            st.markdown("**Highest-scoring districts**")
            for _, r in top3.iterrows():
                val = r[metric]
                col_hex, _ = _risk_color(val)
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;padding:7px 11px;"
                    f"background:{ROW_BG};border:1px solid rgba(148,163,184,0.18);border-radius:10px;margin-bottom:6px;font-size:0.84rem;'>"
                    f"<span><b style='color:{ROW_TEXT};'>{html.escape(_short(r['region']))}</b> <span style='color:{ROW_MUTED};'>· {html.escape(r['zone'])}</span></span>"
                    f"<strong style='font-family:JetBrains Mono,monospace;color:{col_hex};'>{val:.0f}/100</strong></div>",
                    unsafe_allow_html=True,
                )
            st.caption("Hover any district for climatic zone, rainfall trend direction, and signal confidence.")

        with colB:
            mdf = imp.copy()
            mdf["risk"] = mdf[metric]
            mdf["name"] = mdf["region"].map(_short)
            mdf["confidence"] = mdf["confidence"].round(2)
            if use_choropleth:
                fig_map = px.choropleth_map(
                    mdf, geojson=D["geojson"], locations="region", featureidkey="properties.shapeName",
                    color="risk", color_continuous_scale="YlOrRd", range_color=(0, 100),
                    map_style=MAP_STYLE, zoom=6.4, center=dict(lat=7.85, lon=80.7),
                    opacity=0.86, hover_name="name", height=560,
                    hover_data={"zone": True, "direction": True, "risk": ":.0f", "region": False},
                    labels={"risk": "Risk (0–100)"},
                )
                fig_map.update_layout(margin=dict(l=0, r=0, t=0, b=0))
            else:
                fig_map = px.scatter_map(
                    mdf, lat="lat", lon="lon", size="risk", color="risk",
                    color_continuous_scale="YlOrRd", size_max=32, zoom=6.4,
                    center=dict(lat=7.85, lon=80.7), hover_name="name",
                    range_color=(0, 100), height=560,
                )
                fig_map.update_traces(
                    customdata=mdf[["zone", "direction", "confidence"]].values,
                    hovertemplate="<b>%{hovertext}</b><br>%{customdata[0]}<br>"
                    "Trend: %{customdata[1]}<br>Risk: %{marker.size:.0f}/100<br>"
                    "Signal confidence: %{customdata[2]}<extra></extra>",
                )
                fig_map.update_layout(map_style=MAP_STYLE, margin=dict(l=0, r=0, t=0, b=0))
            st.plotly_chart(fig_map, use_container_width=True, theme=None, config={"displayModeBar": False})

    with st.container(border=True):
        ui_card_header(
            "District × Season Rainfall Signal During El Niño (% vs normal)",
            "Blue = wetter, red = drier. ** = significant (q < 0.05), * = suggestive (q < 0.10) after Benjamini–Hochberg FDR correction.",
        )
        pct = analysis.region_season_matrix(composite, "precip_pct")
        qm = analysis.region_season_matrix(composite, "q_value")
        text = pct.copy().astype(object)
        for r in pct.index:
            for c in pct.columns:
                v = pct.loc[r, c]
                if pd.isna(v):
                    text.loc[r, c] = ""
                    continue
                q = qm.loc[r, c]
                mark = "**" if q < 0.05 else "*" if q < 0.10 else ""
                text.loc[r, c] = f"{v:+.0f}{mark}"
        pct_lbl = pct.rename(columns=SEASON_LABELS)
        pct_lbl.index = [_short(r) for r in pct_lbl.index]
        fig_hm = px.imshow(
            pct_lbl, color_continuous_scale="RdBu", zmin=-60, zmax=60,
            aspect="auto", labels=dict(color="% vs normal"),
        )
        fig_hm.update_traces(text=text.values, texttemplate="%{text}", textfont=dict(size=11))
        fig_hm.update_layout(height=max(460, 23 * len(pct_lbl) + 80), margin=dict(t=10))
        st.plotly_chart(fig_hm, use_container_width=True, theme=None, config={"displayModeBar": False})

    with st.container(border=True):
        ui_card_header(
            "ENSO Lead / Lag — How Far ONI Precedes Rainfall",
            "Positive lag means ONI leads Sri Lanka's rainfall anomaly by that many months.",
        )
        lag_show = lag_df[["region", "best_lag", "best_r", "best_p"]].copy()
        lag_show["region"] = lag_show["region"].map(_short)
        lag_show.columns = ["District", "Best lag (mo)", "Peak corr (r)", "p-value"]
        lagp = lag_df.copy()
        lagp["name"] = lagp["region"].map(_short)
        figl = px.bar(
            lagp.sort_values("best_r"), x="name", y="best_r", color="best_lag",
            color_continuous_scale="Tealgrn", height=360,
            labels=dict(best_r="Peak ONI↔rain corr (r)", best_lag="Lag (mo)", name=""),
        )
        cL, cR = st.columns([2, 1])
        cL.plotly_chart(figl, use_container_width=True, theme=None, config={"displayModeBar": False})
        cR.dataframe(lag_show.round(3), use_container_width=True, hide_index=True, height=360)


# =========================================================================== #
# PAGE 4: Districts (CHIRPS + SPI + Export + MODIS)
# =========================================================================== #
elif page == "Districts":
    ui_page_header("25-District Satellite Analysis (CHIRPS & MODIS)", PAGE_INTRO[page])

    d_geojson = D["geojson"]
    d_comp, d_imp, d_cells = D["comp"], D["imp"], D["cells"]
    d_span, d_spi, d_enspi = D["span"], D["spi_cur"], D["en_spi3"]
    d_meta, d_table = D["meta"], D["table"]

    _driest = _short(d_spi.loc[d_spi["SPI6"].idxmin(), "region"])
    _fimsig = int(d_comp[(d_comp["season"] == "FIM") & (d_comp["significant"])].shape[0])

    top_l, top_r = st.columns([3, 1.1])
    with top_l:
        ui_callout(
            "Satellite Summary",
            f"Right now <b>{in_drought} of 25 districts are in drought</b> (SPI-6 &lt; −1), "
            f"the driest being <b>{html.escape(_driest)}</b> (SPI-6 {d_spi['SPI6'].min():+.2f}). "
            f"Historically, El Niño's March–April drying is statistically significant in <b>{_fimsig} of 25</b> districts.",
            tone="warn" if in_drought >= 5 else "info",
        )
    with top_r:
        csv_bytes, pdf_bytes = _report_bytes(d_table, status.headline, impacts.national_summary(d_imp))
        with st.container(border=True):
            st.markdown("<div style='font-size:0.75rem;font-weight:700;color:#94A3B8;margin-bottom:6px;text-transform:uppercase;letter-spacing:0.06em;'>Export Report</div>", unsafe_allow_html=True)
            dl1, dl2 = st.columns(2)
            dl1.download_button("CSV", csv_bytes, "srilanka_elnino_districts.csv", "text/csv", use_container_width=True)
            dl2.download_button("PDF", pdf_bytes, "srilanka_elnino_report.pdf", "application/pdf", use_container_width=True)

    if d_geojson is not None:
        with st.container(border=True):
            cc0, cc1 = st.columns([1.05, 2.2])
            with cc0:
                ui_card_header("Satellite Map Layer", "Switch between sector risk, seasonal rain, and SPI drought.")
                layer_group = (
                    st.segmented_control("Category", ["Sector Risk", "Seasonal Rain", "SPI Drought"], default="Sector Risk")
                    if hasattr(st, "segmented_control")
                    else st.radio("Category", ["Sector Risk", "Seasonal Rain", "SPI Drought"], horizontal=True)
                )

                if layer_group == "Seasonal Rain":
                    options = ["FIM", "SWM", "SIM", "NEM"]
                elif layer_group == "SPI Drought":
                    options = ["SPI_now", "SPI_en"]
                else:
                    options = ["overall", "drought", "flood", "agriculture", "hydropower"]

                labels_map = {
                    "overall": "Overall adverse risk",
                    "drought": "Drought risk",
                    "flood": "Flood / landslide risk",
                    "agriculture": "Agriculture risk",
                    "hydropower": "Hydropower risk",
                    "FIM": "Mar–Apr (First Inter-monsoon)",
                    "SWM": "May–Sep (South-West / Yala)",
                    "SIM": "Oct–Nov (Second Inter-monsoon)",
                    "NEM": "Dec–Feb (North-East / Maha)",
                    "SPI_now": "SPI-6 · Current drought state",
                    "SPI_en": "SPI-3 · Mean in El Niño months",
                }
                view = st.radio("Layer", options, format_func=lambda s: labels_map[s], label_visibility="collapsed")

                is_rain = view in ("FIM", "SWM", "SIM", "NEM")
                is_spi = view in ("SPI_now", "SPI_en")
                if is_rain:
                    sub = d_comp[d_comp["season"] == view]
                    val = sub.set_index("region")["precip_pct"]
                    sig = sub.set_index("region")["significant"]
                    cmap, rng, clabel = "RdBu", (-50, 50), "% vs normal"
                elif view == "SPI_now":
                    val, sig = d_spi.set_index("region")["SPI6"], None
                    cmap, rng, clabel = "RdBu", (-2, 2), "SPI-6 (now)"
                elif view == "SPI_en":
                    val, sig = d_enspi, None
                    cmap, rng, clabel = "RdBu", (-0.5, 0.5), "Mean SPI-3 (El Niño)"
                else:
                    val, sig = d_imp.set_index("region")[view], None
                    cmap, rng, clabel = "YlOrRd", (0, 100), "Risk (0–100)"

                st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
                if is_rain:
                    nsig = int(d_comp[(d_comp.season == view)]["significant"].sum())
                    meananom = d_comp[d_comp.season == view]["precip_pct"].mean()
                    st.metric(f"{view} mean anomaly", f"{meananom:+.0f}%")
                    st.metric("Significant districts (q<0.05)", f"{nsig} / 25")
                elif is_spi:
                    st.metric("Districts in drought (SPI-6 < −1)", f"{in_drought} / 25")
                    st.metric("Driest district now", _driest, f"SPI-6 {d_spi['SPI6'].min():+.2f}")
                else:
                    st.metric("Districts analysed", "25")
                    st.metric("Avg CHIRPS cells / district", f"{d_cells.mean():.0f}")
                    st.caption(f"CHIRPS coverage {d_span[0]:%Y}–{d_span[1]:%b %Y}.")

            with cc1:
                mdf = pd.DataFrame({"region": val.index, "value": val.values})
                mdf["name"] = mdf["region"].str.replace(" District", "", regex=False)
                if sig is not None:
                    mdf["sig"] = mdf["region"].map(sig).map({True: "yes", False: "no"})
                fig_ch = px.choropleth_map(
                    mdf, geojson=d_geojson, locations="region", featureidkey="properties.shapeName",
                    color="value", color_continuous_scale=cmap, range_color=rng,
                    map_style=MAP_STYLE, zoom=6.4, center=dict(lat=7.85, lon=80.7),
                    opacity=0.86, hover_name="name", height=580,
                    hover_data={"value": ":.2f", "region": False, **({"sig": True} if sig is not None else {})},
                    labels={"value": clabel},
                )
                fig_ch.update_layout(margin=dict(l=0, r=0, t=0, b=0))
                st.plotly_chart(fig_ch, use_container_width=True, theme=None, config={"displayModeBar": False})

    with st.container(border=True):
        f1, f2, f3 = st.columns([2.2, 1.3, 1.3])
        with f1:
            ui_card_header("All 25 Districts — Scores, Rainfall & SPI", "Filter by climatic zone or search by district name.")
        with f2:
            zone_opts = ["All zones"] + sorted(d_table["zone"].dropna().unique().tolist())
            zone_pick = st.selectbox("Filter zone", zone_opts, label_visibility="collapsed")
        with f3:
            q_search = st.text_input("Search district", placeholder="Search district…", label_visibility="collapsed")

        filtered = d_table.copy()
        if zone_pick != "All zones":
            filtered = filtered[filtered["zone"] == zone_pick]
        if q_search.strip():
            filtered = filtered[filtered["district"].str.contains(q_search.strip(), case=False, na=False)]

        showcols = [
            "district", "zone", "direction", "drought", "flood", "agriculture",
            "hydropower", "overall", "FIM %", "SWM %", "SIM %", "NEM %", "SPI6", "status",
        ]
        showcols = [c for c in showcols if c in filtered.columns]
        grad = [c for c in ["drought", "flood", "agriculture", "hydropower", "overall"] if c in filtered.columns]
        st.dataframe(
            filtered[showcols]
            .style.background_gradient(cmap="YlOrRd", vmin=0, vmax=100, subset=grad)
            .background_gradient(cmap="RdBu", vmin=-50, vmax=50, subset=["FIM %", "SWM %", "SIM %", "NEM %"])
            .background_gradient(cmap="RdBu", vmin=-2, vmax=2, subset=["SPI6"])
            .format({**{c: "{:.0f}" for c in grad + ["FIM %", "SWM %", "SIM %", "NEM %"]}, "SPI6": "{:+.2f}"}),
            use_container_width=True, height=460, hide_index=True,
        )

    with st.container(border=True):
        ui_card_header(
            "MODIS Satellite Vegetation Health (NDVI → VCI)",
            "NASA MODIS MOD13Q1 250 m NDVI (2000–present) per district.",
        )
        shorts = sorted(d_imp["region"].str.replace(" District", "", regex=False))
        vc1, vc2 = st.columns([2.5, 1])
        pick = vc1.selectbox("Select district for MODIS NDVI", shorts, label_visibility="collapsed")
        if vc2.button(f"Load MODIS · {pick}", use_container_width=True):
            st.session_state["veg_district"] = pick + " District"
            st.rerun()

        vd = st.session_state.get("veg_district")
        if vd and vd in d_meta:
            m = d_meta[vd]
            with st.spinner(f"Loading MODIS NDVI for {_short(vd)}…"):
                vci, vcomp = load_vegetation(vd, m["lat"], m["lon"])
            if vci is None:
                st.warning(f"MODIS NDVI unavailable for {_short(vd)}.")
            else:
                short = _short(vd)
                oni_m = enso.monthly_oni(oni_df)
                vv = vci.merge(oni_m.rename("oni"), left_on="date", right_index=True, how="left")
                vv["phase"] = vv["oni"].apply(lambda v: PRETTY.get(enso.classify(v), "n/a") if pd.notna(v) else "n/a")
                mcols = st.columns(4)
                mcols[0].metric(f"{short}: VCI in El Niño", f"{vcomp['El Nino']['vci']:.0f}", help="<35 = vegetation stress")
                mcols[1].metric("VCI in Neutral", f"{vcomp['Neutral']['vci']:.0f}")
                mcols[2].metric("VCI in La Niña", f"{vcomp['La Nina']['vci']:.0f}")
                cr = vcomp["oni_vci_corr"]
                mcols[3].metric("ONI ↔ VCI corr", "n/a" if pd.isna(cr) else f"{cr:+.2f}")

                figv = px.scatter(
                    vv, x="date", y="ndvi", color="phase",
                    color_discrete_map={PRETTY[k]: v for k, v in PHASE_COLORS.items()},
                    height=330, labels=dict(ndvi="Monthly NDVI", phase="ENSO phase", date=""),
                )
                figv.add_scatter(
                    x=vv["date"], y=vv["ndvi"].rolling(6).mean(), mode="lines",
                    line=dict(color="#F8FAFC", width=1.6), name="6-mo mean",
                )
                st.plotly_chart(figv, use_container_width=True, theme=None, config={"displayModeBar": False})


# =========================================================================== #
# PAGE 5: Region Details
# =========================================================================== #
elif page == "Region Details":
    ui_page_header("District Deep-Dive", PAGE_INTRO[page])

    sel_col, info_col = st.columns([1.3, 2.7])
    with sel_col:
        region = st.selectbox("Choose district", list(imp["region"]), format_func=_short)
    row = imp[imp["region"] == region].iloc[0]
    _sp = D["spi_cur"].set_index("region")
    _spi6 = _sp.loc[region, "SPI6"] if region in _sp.index else float("nan")
    _spist = _sp.loc[region, "status"] if region in _sp.index else ""

    with info_col:
        spi_badge_cls = "badge-rose" if (not pd.isna(_spi6) and _spi6 < -1.0) else "badge-sky" if (not pd.isna(_spi6) and _spi6 > 1.0) else "badge-slate"
        spi_pill = f'<span class="badge {spi_badge_cls}">SPI-6 {_spi6:+.2f} · {html.escape(str(_spist))}</span>' if not pd.isna(_spi6) else ""
        st.markdown(
            f"""
            <div style="background:rgba(15,23,42,0.72);border:1px solid rgba(148,163,184,0.16);border-radius:14px;padding:12px 16px;margin-top:4px;">
                <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;">
                    <span style="font-family:'Space Grotesk',sans-serif;font-weight:700;font-size:1.12rem;color:#F8FAFC;">
                        {html.escape(_short(region))} District
                    </span>
                    <span class="badge badge-slate">{html.escape(str(row['zone']))}</span>
                    {spi_pill}
                </div>
                <div style="font-size:0.84rem;color:#94A3B8;margin-top:4px;">{html.escape(str(row['note']))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    rc = st.columns(5)
    for col, key, name in zip(
        rc,
        ["drought", "flood", "agriculture", "hydropower", "overall"],
        ["Drought", "Flood", "Agriculture", "Hydropower", "Overall"],
    ):
        val = row[key]
        val_txt = "n/a" if pd.isna(val) else f"{val:.0f}"
        pct_w = 0 if pd.isna(val) else min(100, max(0, float(val)))
        hex_c, b_cls = _risk_color(val)
        lvl = impacts.risk_label(val)
        col.markdown(
            f"""
            <div class="risk-card">
                <div class="risk-top">
                    <span class="risk-name">{name}</span>
                    <span class="badge {b_cls}">{html.escape(lvl)}</span>
                </div>
                <div class="risk-val">{val_txt}<span style="font-size:0.8rem;color:#64748B;"> /100</span></div>
                <div class="risk-track"><div class="risk-fill" style="width:{pct_w:.0f}%;background:{hex_c};"></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    _cs = composite[composite["region"] == region].dropna(subset=["precip_pct", "q_value"])
    if len(_cs):
        _best = _cs.loc[_cs["q_value"].idxmin()]
        _verdict = (
            "statistically significant" if _best["q_value"] < 0.05
            else "suggestive" if _best["q_value"] < 0.10
            else "not significant"
        )
        ui_callout(
            f"{_short(region)} in Brief",
            f"El Niño's clearest effect here is in the <b>{html.escape(SEASON_LABELS.get(_best['season'], _best['season']))}</b>, "
            f"where rainfall runs <b>{_best['precip_pct']:+.0f}% vs normal</b> ({_verdict})."
            + (f" Current 6-month drought state: <b>SPI-6 {_spi6:+.2f}</b> ({html.escape(str(_spist))})." if not pd.isna(_spi6) else ""),
            tone="info",
        )

    c1, c2 = st.columns([1.45, 1.05])
    with c1:
        with st.container(border=True):
            ui_card_header("Monthly Rainfall by ENSO Phase", "Compare coral (El Niño) against slate (neutral) bars · CHIRPS 1981–present.")
            pc = analysis.phase_composite_by_month(panel, region)
            months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
            figp = go.Figure()
            for phase in ["El Nino", "Neutral", "La Nina"]:
                if phase in pc.columns:
                    figp.add_trace(go.Bar(x=months, y=pc[phase], name=PRETTY[phase], marker_color=PHASE_COLORS[phase]))
            figp.update_layout(barmode="group", height=360, yaxis_title="Mean rainfall (mm/month)")
            st.plotly_chart(figp, use_container_width=True, theme=None, config={"displayModeBar": False})

    with c2:
        with st.container(border=True):
            ui_card_header("Seasonal El Niño Signal", "Detrended season-year samples · Benjamini–Hochberg FDR q-values.")
            cs = composite[composite["region"] == region].copy()
            cs["season"] = cs["season"].map(SEASON_LABELS)
            cs["95% CI (%)"] = cs.apply(
                lambda r: "n/a" if pd.isna(r["ci_low"]) else f"[{r['ci_low']:+.0f}, {r['ci_high']:+.0f}]",
                axis=1,
            )
            cs["Verdict"] = cs["q_value"].apply(
                lambda q: "Significant" if q < 0.05 else "Suggestive" if q < 0.10 else "Not sig."
            )
            tbl = cs[
                ["season", "n_elnino", "n_neutral", "precip_pct", "cohens_d", "q_value", "95% CI (%)", "Verdict"]
            ].rename(
                columns={
                    "season": "Season", "n_elnino": "n El Niño", "n_neutral": "n Neutral",
                    "precip_pct": "Anom %", "cohens_d": "Cohen's d", "q_value": "q (FDR)",
                }
            )
            st.dataframe(tbl.round(3), use_container_width=True, hide_index=True, height=290)
            st.caption("Cohen's d ≈ 0.2 small / 0.5 medium / 0.8 large · 2,000-sample bootstrap CI.")

    if region in D["meta"]:
        with st.expander(f"MODIS Satellite Vegetation (NDVI / VCI) for {_short(region)}"):
            st.caption("On-demand NASA MODIS MOD13Q1 250 m NDVI (2000–present).")
            if st.button(f"Load MODIS vegetation for {_short(region)}", key=f"rd_modis_{region}"):
                st.session_state["rd_veg_loaded"] = region
            if st.session_state.get("rd_veg_loaded") == region:
                m = D["meta"][region]
                with st.spinner(f"Loading MODIS NDVI for {_short(region)}…"):
                    vci, vcomp = load_vegetation(region, m["lat"], m["lon"])
                if vci is None:
                    st.info(f"MODIS NDVI unavailable for {_short(region)}.")
                else:
                    mc = st.columns(4)
                    mc[0].metric("VCI in El Niño", f"{vcomp['El Nino']['vci']:.0f}", help="<35 = stress")
                    mc[1].metric("VCI in Neutral", f"{vcomp['Neutral']['vci']:.0f}")
                    mc[2].metric("VCI in La Niña", f"{vcomp['La Nina']['vci']:.0f}")
                    cr = vcomp["oni_vci_corr"]
                    mc[3].metric("ONI ↔ VCI corr", "n/a" if pd.isna(cr) else f"{cr:+.2f}")
                    oni_m = enso.monthly_oni(oni_df)
                    vv = vci.merge(oni_m.rename("oni"), left_on="date", right_index=True, how="left")
                    vv["phase"] = vv["oni"].apply(lambda v: PRETTY.get(enso.classify(v), "n/a") if pd.notna(v) else "n/a")
                    figv = px.scatter(
                        vv, x="date", y="ndvi", color="phase",
                        color_discrete_map={PRETTY[k]: v for k, v in PHASE_COLORS.items()},
                        height=280, labels=dict(ndvi="Monthly NDVI", phase="ENSO phase", date=""),
                    )
                    figv.add_scatter(
                        x=vv["date"], y=vv["ndvi"].rolling(6).mean(), mode="lines",
                        line=dict(color="#F8FAFC", width=1.5), name="6-mo mean",
                    )
                    st.plotly_chart(figv, use_container_width=True, theme=None, config={"displayModeBar": False})


# =========================================================================== #
# PAGE 6: Sector Impacts
# =========================================================================== #
elif page == "Sector Impacts":
    ui_page_header("Sectoral Impact Scores (All 25 Districts)", PAGE_INTRO[page])

    s = summary
    ui_callout(
        "National Sector Summary",
        f"In a typical El Niño, <b>{s['regions_drier']} of {len(imp)} districts trend drier</b> and {s['regions_wetter']} wetter. "
        f"Highest overall exposure is in <b>{html.escape(', '.join(_short(r) for r in s['top_risk_regions']))}</b>. "
        f"Mean sector pressure: <b>Drought {s['drought']:.0f}</b> · <b>Agriculture {s['agriculture']:.0f}</b> · "
        f"<b>Flood {s['flood']:.0f}</b> · <b>Hydropower {s['hydropower']:.0f}</b> (indicative 0–100 scale).",
        tone="info",
    )

    sc = st.columns(4)
    sc[0].metric("Mean Drought Risk", f"{s['drought']:.0f} / 100")
    sc[1].metric("Mean Agriculture Risk", f"{s['agriculture']:.0f} / 100")
    sc[2].metric("Mean Flood Risk", f"{s['flood']:.0f} / 100")
    sc[3].metric("Mean Hydropower Risk", f"{s['hydropower']:.0f} / 100")

    with st.expander("Note on heuristic sector scores"):
        st.markdown(
            "These 0–100 scores weight significance-tested rainfall signals by each zone's sector relevance. "
            "They are **not** calibrated against observed drought, crop-yield, reservoir, or flood records."
        )

    with st.container(border=True):
        ui_card_header("District Sector Comparison Chart", "Sort districts by any sector to spot hotspots immediately.")
        sort_by = st.selectbox(
            "Sort districts by",
            ["overall", "drought", "flood", "agriculture", "hydropower"],
            format_func=lambda k: k.capitalize(),
        )
        order = imp.sort_values(sort_by, ascending=False)["region"].map(_short).tolist()
        long = imp.copy()
        long["name"] = long["region"].map(_short)
        long = long.melt(
            id_vars="name", value_vars=["drought", "flood", "agriculture", "hydropower"],
            var_name="sector", value_name="score",
        ).dropna()
        long["sector"] = long["sector"].str.capitalize()
        figb = px.bar(
            long, x="name", y="score", color="sector", barmode="group",
            category_orders={"name": order},
            color_discrete_map={"Drought": "#FBBF24", "Flood": "#38BDF8", "Agriculture": "#34D399", "Hydropower": "#A78BFA"},
            height=420, labels=dict(score="Risk score (0–100)", name="", sector=""),
        )
        st.plotly_chart(figb, use_container_width=True, theme=None, config={"displayModeBar": False})

    with st.container(border=True):
        ui_card_header("Full Sector Score Table", "Confidence (0–1) reflects statistical certainty of the dominant seasonal signal.")
        show = imp[["region", "zone", "direction", "confidence", "drought", "flood", "agriculture", "hydropower", "overall"]].copy()
        show["region"] = show["region"].map(_short)
        show = show.rename(columns={"region": "District"}).sort_values("overall", ascending=False)
        st.dataframe(
            show.style.background_gradient(
                cmap="YlOrRd", subset=["drought", "flood", "agriculture", "hydropower", "overall"], vmin=0, vmax=100,
            ).format(
                {**{c: "{:.0f}" for c in ["drought", "flood", "agriculture", "hydropower", "overall"]}, "confidence": "{:.2f}"}
            ),
            use_container_width=True, height=480, hide_index=True,
        )


# =========================================================================== #
# PAGE 7: ENSO Events
# =========================================================================== #
elif page == "ENSO Events":
    ui_page_header("ENSO Events — Developing-Year Life Cycle", PAGE_INTRO[page])

    dev = D["dev"].dropna(subset=["mean_pct"]).copy()
    if len(dev):
        simrow = dev[dev["season"] == "SIM"]
        strongest = dev.sort_values("p").iloc[0]
        if len(simrow):
            srow = simrow.iloc[0]
            verdict = "statistically significant" if srow["p"] < 0.05 else "suggestive" if srow["p"] < 0.10 else "not significant"
            lead = f"the <b>October–November (developing-year) rains run {srow['mean_pct']:+.0f}%</b> ({verdict}, p = {srow['p']:.2f})"
        else:
            lead = f"the strongest national signal is {html.escape(strongest['rel_season'])} ({strongest['mean_pct']:+.0f}%)"
        ui_callout(
            "What Historical Events Show",
            f"Averaged over every El Niño since 1981, {lead}. That is the robust, flood-relevant signal. "
            "South-west and north-east monsoon shifts are weaker, and Eastern- vs Central-Pacific events affect Sri Lanka similarly.",
            tone="info",
        )

    with st.container(border=True):
        ui_card_header(
            "Event-Relative National Rainfall Anomaly (Y0 → Y1)",
            "Bars = mean anomaly vs non-event years; whiskers = bootstrap 95% CI.",
        )
        dev["err_low"] = dev["mean_pct"] - dev["ci_low"]
        dev["err_high"] = dev["ci_high"] - dev["mean_pct"]
        dev["sig"] = dev["p"].apply(
            lambda p: "Significant (p < 0.05)" if p < 0.05 else "Suggestive (p < 0.10)" if p < 0.10 else "Not significant"
        )
        figd = px.bar(
            dev, x="mean_pct", y="rel_season", orientation="h", color="sig", height=360,
            color_discrete_map={
                "Significant (p < 0.05)": "#38BDF8",
                "Suggestive (p < 0.10)": "#FBBF24",
                "Not significant": "#475569",
            },
            labels=dict(mean_pct="National rainfall anomaly (%)", rel_season="", sig=""),
            error_x="err_high", error_x_minus="err_low",
        )
        figd.add_vline(x=0, line_color="#94A3B8", line_width=1.2)
        st.plotly_chart(figd, use_container_width=True, theme=None, config={"displayModeBar": False})

    cE1, cE2 = st.columns([3, 2])
    with cE1:
        with st.container(border=True):
            ui_card_header("Detected El Niño Events & Pacific Flavour", "Events with CHIRPS coverage since 1981.")
            et = D["events"].copy()
            et = et[et["y1"] >= D["span"][0].year]
            et["event"] = et["y0"].astype(str) + "–" + et["y1"].astype(str).str[-2:]
            show = et[["event", "peak_oni", "nino3", "nino4", "flavour"]].rename(
                columns={"event": "Event", "peak_oni": "Peak ONI", "nino3": "Niño-3", "nino4": "Niño-4", "flavour": "Type"}
            )
            st.dataframe(show.round(2), use_container_width=True, hide_index=True, height=340)

    with cE2:
        with st.container(border=True):
            ui_card_header("Eastern- vs Central-Pacific", "Oct–Nov rainfall anomaly by event flavour.")
            fl = D["flavour"].dropna(subset=["mean_pct"])
            figf = px.bar(
                fl, x="flavour", y="mean_pct", color="flavour", height=310,
                color_discrete_map={"Eastern-Pacific": "#FB7185", "Central-Pacific": "#A78BFA"},
                labels=dict(mean_pct="Oct–Nov anomaly (%)", flavour=""),
            )
            figf.update_layout(showlegend=False)
            st.plotly_chart(figf, use_container_width=True, theme=None, config={"displayModeBar": False})


# =========================================================================== #
# PAGE 8: Ocean Drivers (ENSO vs IOD)
# =========================================================================== #
elif page == "Ocean Drivers":
    ui_page_header("Ocean Drivers — ENSO, La Niña & Indian Ocean Dipole", PAGE_INTRO[page])

    A = D["iod"]
    dmi = D["dmi"]

    def _phase_pct(comp, key, col="phase"):
        r = comp[comp[col] == key]
        return float(r["mean_pct"].iloc[0]) if len(r) else float("nan")

    _en = _phase_pct(A["enso_comp"], "El Nino")
    _ln = _phase_pct(A["enso_comp"], "La Nina")
    _pi = _phase_pct(A["iod_comp"], "Positive IOD")
    _pp = A["partial"]
    if not pd.isna(_en):
        enso_driver = (not pd.isna(_pp["enso_p"])) and _pp["enso_p"] < 0.05
        verdict_txt = (
            f"<b>ENSO is the significant independent driver</b> (p = {_pp['enso_p']:.2f}), "
            "while the IOD's solo effect is <b>not</b> independently significant — much of the large positive-IOD "
            "composite is shared with ENSO."
            if enso_driver
            else "neither driver is independently significant in this record."
        )
        ui_callout(
            "Two-Ocean Attribution (Oct–Nov)",
            f"El Niño makes Oct–Nov <b>{_en:+.0f}% wetter</b> and La Niña <b>{_ln:+.0f}%</b> (drier). "
            f"Positive IOD looks even stronger (<b>{_pi:+.0f}%</b>), but ONI and DMI are correlated "
            f"(r = {_pp['oni_dmi_corr']:+.2f}). Multiple regression isolates each ocean: {verdict_txt}",
            tone="info",
        )

    if len(dmi):
        with st.container(border=True):
            ui_card_header("Indian Ocean Dipole Mode Index (DMI) — 40-Year History", "HadISST DMI from NOAA PSL.")
            dd = dmi[dmi["date"] >= dmi["date"].max() - pd.DateOffset(years=40)]
            figm = go.Figure()
            figm.add_hrect(y0=0.4, y1=3, fillcolor="#FB7185", opacity=0.07, line_width=0)
            figm.add_hrect(y0=-3, y1=-0.4, fillcolor="#38BDF8", opacity=0.07, line_width=0)
            figm.add_hline(y=0.4, line_dash="dot", line_color="#FB7185", annotation_text="+IOD (+0.4 °C)")
            figm.add_hline(y=-0.4, line_dash="dot", line_color="#38BDF8", annotation_text="−IOD (−0.4 °C)")
            figm.add_trace(go.Scatter(x=dd["date"], y=dd["dmi"], mode="lines", line=dict(color="#2DD4BF", width=1.8), name="DMI"))
            figm.update_layout(height=290, yaxis_title="DMI (°C)", hovermode="x unified")
            st.plotly_chart(figm, use_container_width=True, theme=None, config={"displayModeBar": False})

    cL, cR = st.columns(2)
    with cL:
        with st.container(border=True):
            ui_card_header("Oct–Nov Rainfall by ENSO Phase", "Mean national anomaly vs neutral years.")
            enso_c = A["enso_comp"].copy()
            enso_c["label"] = enso_c["phase"].map({"El Nino": "El Niño", "Neutral": "Neutral", "La Nina": "La Niña"})
            figE = px.bar(
                enso_c, x="label", y="mean_pct", color="label", height=300,
                color_discrete_map={"El Niño": "#FB7185", "Neutral": "#64748B", "La Niña": "#38BDF8"},
                labels=dict(mean_pct="Oct–Nov anomaly (%)", label=""),
            )
            figE.update_layout(showlegend=False)
            st.plotly_chart(figE, use_container_width=True, theme=None, config={"displayModeBar": False})

    with cR:
        with st.container(border=True):
            ui_card_header("Oct–Nov Rainfall by IOD Phase", "Simple composite before controlling for ENSO.")
            figI = px.bar(
                A["iod_comp"], x="phase", y="mean_pct", color="phase", height=300,
                color_discrete_map={"Positive IOD": "#FB7185", "Neutral IOD": "#64748B", "Negative IOD": "#38BDF8"},
                labels=dict(mean_pct="Oct–Nov anomaly (%)", phase=""),
            )
            figI.update_layout(showlegend=False)
            st.plotly_chart(figI, use_container_width=True, theme=None, config={"displayModeBar": False})

    p = A["partial"]
    with st.container(border=True):
        ui_card_header("Multiple Regression Attribution", f"Regressing Oct–Nov rainfall on both standardised indices (n = {p['n']} seasons).")
        m = st.columns(4)
        m[0].metric(
            "ENSO independent β",
            "—" if pd.isna(p["enso_beta"]) else f"{p['enso_beta']:+.2f}",
            "n/a" if pd.isna(p["enso_p"]) else f"p = {p['enso_p']:.3f}" + (" ✓" if p["enso_p"] < 0.05 else ""),
        )
        m[1].metric(
            "IOD independent β",
            "—" if pd.isna(p["iod_beta"]) else f"{p['iod_beta']:+.2f}",
            "n/a" if pd.isna(p["iod_p"]) else f"p = {p['iod_p']:.3f}" + (" ✓" if p["iod_p"] < 0.05 else ""),
        )
        m[2].metric("ONI ↔ DMI corr (r)", "—" if pd.isna(p["oni_dmi_corr"]) else f"{p['oni_dmi_corr']:+.2f}")
        m[3].metric("Model R²", "—" if pd.isna(p["r2"]) else f"{p['r2']:.2f}")

    with st.container(border=True):
        ui_card_header("ENSO × IOD Joint Interaction (Oct–Nov)", "Small sample sizes (n shown) — indicative only.")
        j = A["joint"].copy()
        j["enso"] = j["enso"].map({"El Nino": "El Niño", "La Nina": "La Niña"})
        j = j.rename(columns={"enso": "ENSO", "iod": "IOD", "n": "n (seasons)", "mean_pct": "Oct–Nov anomaly (%)"})
        st.dataframe(j.round(1), use_container_width=True, hide_index=True)

    # Live Madden-Julian Oscillation (MJO) Wheeler-Hendon Phase Space
    if not mjo_df.empty:
        latest_mjo = mjo_df.iloc[-1]
        mjo_info = mjo.mjo_implication(int(latest_mjo["phase"]), float(latest_mjo["amp"]))
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        ui_callout(f"Sub-Seasonal MJO Tracker · {mjo_info['label']}", mjo_info["summary"], tone=mjo_info["tone"])

        with st.container(border=True):
            ui_card_header(
                f"Madden–Julian Oscillation (MJO) Phase Space (Last 40 Days → {latest_mjo['date']:%d %b %Y})",
                "NOAA PSL OMI index aligned to Wheeler–Hendon space. Phases 2–3 (Indian Ocean) enhance Sri Lanka rainfall.",
            )
            m_left, m_right = st.columns([1.6, 1])
            with m_left:
                tail40 = mjo_df.tail(40).copy()
                theta = np.linspace(0, 2 * np.pi, 180)
                fig_mjo = go.Figure()
                # Unit circle (weak MJO boundary)
                fig_mjo.add_trace(
                    go.Scatter(
                        x=np.cos(theta), y=np.sin(theta), mode="lines",
                        line=dict(color="rgba(148, 163, 184, 0.35)", dash="dot", width=1.4),
                        showlegend=False, hoverinfo="skip",
                    )
                )
                # Octant radial lines
                for deg in range(0, 360, 45):
                    rad = np.deg2rad(deg)
                    fig_mjo.add_trace(
                        go.Scatter(
                            x=[np.cos(rad), 3.4 * np.cos(rad)], y=[np.sin(rad), 3.4 * np.sin(rad)],
                            mode="lines", line=dict(color="rgba(148, 163, 184, 0.14)", width=1),
                            showlegend=False, hoverinfo="skip",
                        )
                    )
                # 40-day trajectory
                fig_mjo.add_trace(
                    go.Scatter(
                        x=tail40["rmm1"], y=tail40["rmm2"], mode="lines+markers",
                        name="40-day trajectory",
                        line=dict(color="#38BDF8", width=2.2),
                        marker=dict(size=5, color=np.linspace(0.2, 1.0, len(tail40)), colorscale="Tealgrn"),
                        text=tail40["date"].dt.strftime("%d %b %Y"),
                        hovertemplate="<b>%{text}</b><br>RMM1: %{x:+.2f}<br>RMM2: %{y:+.2f}<extra></extra>",
                    )
                )
                # Latest point highlight
                fig_mjo.add_trace(
                    go.Scatter(
                        x=[latest_mjo["rmm1"]], y=[latest_mjo["rmm2"]], mode="markers",
                        name=f"Latest ({latest_mjo['date']:%d %b})",
                        marker=dict(size=13, color="#FB7185", line=dict(color="#FFFFFF", width=2)),
                        hovertemplate=f"<b>Latest ({latest_mjo['date']:%d %b %Y})</b><br>Phase {int(latest_mjo['phase'])} · Amp {latest_mjo['amp']:.2f}<extra></extra>",
                    )
                )
                # Phase labels around perimeter
                phase_pos = [
                    (-2.8, -1.2, "P1"), (-1.2, -2.8, "P2 · Wet SL"), (1.2, -2.8, "P3 · Wet SL"),
                    (2.8, -1.2, "P4"), (2.8, 1.2, "P5"), (1.2, 2.8, "P6 · Dry SL"),
                    (-1.2, 2.8, "P7 · Dry SL"), (-2.8, 1.2, "P8"),
                ]
                for px_l, py_l, plbl in phase_pos:
                    col_l = "#7DD3FC" if "Wet" in plbl else "#FCD34D" if "Dry" in plbl else "#64748B"
                    fig_mjo.add_annotation(x=px_l, y=py_l, text=plbl, showarrow=False, font=dict(size=11, color=col_l))

                fig_mjo.update_layout(
                    height=390,
                    xaxis=dict(range=[-3.5, 3.5], title="RMM1 (≈ OMI PC2)", zeroline=True),
                    yaxis=dict(range=[-3.5, 3.5], title="RMM2 (≈ −OMI PC1)", zeroline=True, scaleanchor="x", scaleratio=1),
                )
                st.plotly_chart(fig_mjo, use_container_width=True, theme=None, config={"displayModeBar": False})

            with m_right:
                st.metric("Current MJO Phase", f"Phase {int(latest_mjo['phase'])}", mjo_info["region"])
                st.metric("MJO Amplitude", f"{latest_mjo['amp']:.2f}", "Active (≥1.0)" if latest_mjo["active"] else "Weak (<1.0)")
                st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
                st.caption(
                    "**Why MJO matters for Sri Lanka:** While ENSO sets the *seasonal* backdrop (months), "
                    "the MJO governs *1–3 week* rainfall bursts. An active MJO crossing the Indian Ocean "
                    "(**Phases 2–3**) during an El Niño October–November compounds flash-flood and landslide risk."
                )


# =========================================================================== #
# PAGE 10: Sri Lanka Emergency Authorities & Contacts
# =========================================================================== #
elif page == "Emergency Contacts":
    ui_page_header("Sri Lanka Emergency Authorities & Official Contacts", PAGE_INTRO[page])

    ui_callout(
        "Official Warnings First",
        "This dashboard is an independent analytical aid. During heavy rainfall, floods, landslides, droughts, or severe heat, "
        "always follow official advisories from the <b>Disaster Management Centre (DMC)</b>, <b>Department of Meteorology</b>, "
        "<b>NBRO</b>, and <b>Department of Irrigation</b>.",
        tone="rose",
    )

    # 4 Quick-Dial National Hotlines
    h1, h2, h3, h4 = st.columns(4)
    hotlines = [
        (h1, "DMC Disaster Hotline", "117", "24/7 Emergency Operations", "#FB7185", "tel:117"),
        (h2, "Suwa Seriya Ambulance", "1990", "Free 24/7 Pre-Hospital Care", "#38BDF8", "tel:1990"),
        (h3, "Sri Lanka Police", "119", "24/7 Police Emergency", "#FBBF24", "tel:119"),
        (h4, "Fire & Rescue", "110", "Fire & Rescue Services", "#34D399", "tel:110"),
    ]
    for col, title, num, sub, color, href in hotlines:
        col.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-accent-bar" style="background: linear-gradient(90deg, {color}, transparent);"></div>
                <div class="kpi-label">{html.escape(title)}</div>
                <div class="kpi-value"><a href="{href}" style="color:{color};text-decoration:none;">{num}</a></div>
                <div class="kpi-sub">{html.escape(sub)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # 2x2 Bento Grid of Official Authorities
    a1, a2 = st.columns(2)
    with a1:
        with st.container(border=True):
            ui_card_header("Disaster Management Centre (DMC)", "Floods, cyclones, drought relief & 24/7 national coordination.")
            st.markdown(
                """
- **Address:** 120/2, Vidya Mawatha, Colombo 07, Sri Lanka
- **24/7 Hotline:** **117**
- **Emergency Operations Centre (EOC):** +94 11 213 6222 / +94 11 267 0002
- **General Line:** +94 11 213 6136
- **Email:** `eoc@dmc.gov.lk` / `info@dmc.gov.lk`
- **Portal:** [www.dmc.gov.lk](https://www.dmc.gov.lk)
                """
            )
        with st.container(border=True):
            ui_card_header("National Building Research Organisation (NBRO)", "Landslide early warnings, slope monitoring & hill-country advisories.")
            st.markdown(
                """
- **Address:** 99/1, Jawatta Road, Colombo 05, Sri Lanka
- **Telephone:** +94 11 258 8946
- **Role:** Issues Level 1 (Watch), Level 2 (Alert), and Level 3 (Evacuation) landslide warnings across high-risk districts (Ratnapura, Kalutara, Kegalle, Kandy, Nuwara Eliya, Badulla, Matale, Matara, Galle).
- **Portal:** [www.nbro.gov.lk](https://www.nbro.gov.lk)
                """
            )

    with a2:
        with st.container(border=True):
            ui_card_header("Department of Meteorology, Sri Lanka", "Official weather forecasts, severe rain, wind & heatwave advisories.")
            st.markdown(
                """
- **Address:** 383, Bauddhaloka Mawatha, Colombo 07, Sri Lanka
- **Weather Inquiries Hotline:** +94 11 268 6686
- **Main Lines:** +94 11 269 4846 / +94 11 269 4847
- **Additional Lines:** +94 11 268 2669 / +94 11 268 1647
- **Portal:** [meteo.gov.lk](https://meteo.gov.lk)
                """
            )
        with st.container(border=True):
            ui_card_header("Department of Irrigation, Sri Lanka", "River basin flood levels, major reservoir storage & spill-gate alerts.")
            st.markdown(
                """
- **Address:** P.O. Box 1138, No. 230, Bauddhaloka Mawatha, Colombo 07, Sri Lanka
- **Telephone:** +94 11 258 1162 / +94 11 258 4984
- **Email:** `info@irrigation.gov.lk`
- **Role:** Real-time water-level monitoring for Kelani, Kalu, Gin, Nilwala, Mahaweli, and dry-zone irrigation tanks.
- **Portal:** [www.irrigation.gov.lk](https://www.irrigation.gov.lk)
                """
            )


# =========================================================================== #
# PAGE 11: Methods
# =========================================================================== #
elif page == "Methods":
    ui_page_header("Methodology, Key Findings & Limitations", PAGE_INTRO[page])

    m1, m2 = st.columns(2)
    with m1:
        with st.container(border=True):
            ui_card_header("Key Empirical Findings")
            st.markdown(
                """
- **First inter-monsoon (Mar–Apr) drying** survives FDR correction in **21 / 25 districts** (q ≈ 0.0002), appearing mainly in the event **decay year**.
- **Second inter-monsoon (Oct–Nov) enhancement** (+18% nationally, p ≈ 0.003) is significant in the **event-aligned developing-year composite**, and *suggestive* under strict per-district FDR.
- **South-west & north-east monsoon** signals are weak / not significant; Eastern- and Central-Pacific flavours behave similarly in this record.
- **ENSO vs IOD**: Multiple regression shows ENSO is the significant independent Oct–Nov driver; IOD's apparent composite is largely shared with ENSO.
                """
            )
    with m2:
        with st.container(border=True):
            ui_card_header("Caveats & Honest Limitations")
            st.markdown(
                """
- **Sector impact scores are an un-validated heuristic** (comparative across districts, not calibrated to observed yields, reservoirs, or floods).
- **CHIRPS (~5 km)** smooths very local extremes and is weaker over steep central-highland orography; NDVI is confounded by irrigation.
- **Spatial correlation**: 25 districts are not 25 independent statistical trials.
- **Statistical forecast**: Persistence-plus-tendency, **not** a dynamical coupled-model simulation — consult NOAA CPC and Sri Lanka's Department of Meteorology for operational decisions.
                """
            )

    with st.expander("1. Data Sources (NOAA CPC/PSL, CHIRPS, MODIS, geoBoundaries)", expanded=True):
        st.markdown(
            """
- **ENSO state (NOAA CPC):** Oceanic Niño Index (ONI), SOI, and raw Niño-3.4 are fetched live. Sustained ONI ≥ +0.5 °C over five overlapping seasons defines El Niño.
- **Satellite rainfall (UCSB CHIRPS v2.0):** ~5 km gridded satellite-and-station rainfall (1981–present) clipped to Sri Lanka and zonally averaged over all 25 geoBoundaries ADM2 district polygons.
- **Indian Ocean Dipole (NOAA PSL):** HadISST Dipole Mode Index (DMI) for two-ocean attribution.
- **Satellite vegetation (NASA MODIS MOD13Q1):** 250 m NDVI (2000–present) converted to the Vegetation Condition Index (VCI; Kogan, 1995).
            """
        )

    with st.expander("2. Statistical Testing & Event Framework"):
        st.markdown(
            """
- **Event-based, detrended composites:** Rainfall is aggregated to seasonal totals per season-year (independent ENSO *years*, not autocorrelated months) and linearly detrended per district × season.
- **Multiple-comparison control:** El Niño vs neutral years are compared with **Welch's t-test**, **Mann–Whitney U**, **Cohen's _d_**, and **2,000-sample bootstrap 95% CIs**, with **Benjamini–Hochberg FDR correction** across all 100 district × season tests.
- **Canonical life cycle:** Discrete events are aligned to developing year (Y0) → decay year (Y1) and classified into Eastern-Pacific vs Central-Pacific flavours using peak Niño-3 vs Niño-4 anomalies.
            """
        )

    with st.expander("3. Sector Risk Heuristic, SPI Drought Index & Reporting"):
        st.markdown(
            """
- **Sector impact model:** Uses FDR-confidence-damped effect sizes of physically causal seasons (worst-case per sector; signed weighted mean for direction) so statistical noise cannot manufacture risk.
- **Drought index (SPI-3 / 6 / 12):** WMO-standard gamma distribution fit per district and calendar month (McKee et al., 1993).
- **Reporting:** District scores, seasonal anomalies, and current SPI export cleanly to **CSV** and multi-page **PDF** reports.

*Method informed by Zubair & Ropelewski (2006), McKee et al. (1993), and Kogan (1995).*
            """
        )


# --------------------------------------------------------------------------- #
# Clean inline footer
# --------------------------------------------------------------------------- #
st.markdown(
    f"""
    <div class="app-footer">
        <div>
            Developed by <a href="https://dineshmadhushanka.vercel.app/" target="_blank">Dinesh Madhushanka ↗</a>
            &nbsp;·&nbsp; El Niño × Sri Lanka
        </div>
        <div>
            Analytical aid, not an official forecast · CHIRPS {panel['date'].min():%Y}–{panel['date'].max():%b %Y}
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)
