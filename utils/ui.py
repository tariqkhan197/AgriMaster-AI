"""Shared layout components: CSS, sidebar, top bar, page headers, cards and notes."""
from __future__ import annotations

import html

import streamlit as st

from utils.config import APP_NAME, ASSETS_DIR

ICONS = {
    "leaf": '<path d="M11 20A7 7 0 0 1 9.8 6.1C15.5 5 17 4.48 19 2c1 2 2 4.18 2 8 0 5.5-4.78 10-10 10Z"/><path d="M2 21c0-3 1.85-5.36 5.08-6C9.5 14.52 12 13 13 12"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "pin": '<path d="M20 10c0 6-8 12-8 12s-8-6-8-12a8 8 0 0 1 16 0Z"/><circle cx="12" cy="10" r="3"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "drop": '<path d="M12 22a7 7 0 0 0 7-7c0-2-1-3.9-3-5.5s-3.5-4-4-6.5c-.5 2.5-2 4.9-4 6.5C6 11.1 5 13 5 15a7 7 0 0 0 7 7z"/>',
    "copy": '<rect width="14" height="14" x="8" y="8" rx="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "sparkle": '<path d="M12 3l1.9 5.8L20 10l-6.1 1.9L12 18l-1.9-6.1L4 10l6.1-1.2z"/>',
    "download": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="M7 10l5 5 5-5"/><path d="M12 15V3"/>',
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><path d="M14 2v6h6"/>',
    "chart": '<path d="M3 3v18h18"/><path d="M7 16v-4"/><path d="M12 16V8"/><path d="M17 16v-7"/>',
    "layers": '<path d="m12 2 10 5-10 5L2 7z"/><path d="m2 17 10 5 10-5"/><path d="m2 12 10 5 10-5"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "alert": '<path d="m21.7 18-8-14a2 2 0 0 0-3.4 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.7-3Z"/><path d="M12 9v4"/><path d="M12 17h.01"/>',
    "sprout": '<path d="M7 20h10"/><path d="M10 20c5.5-2.5.8-6.4 3-10"/><path d="M9.5 9.4c1.1.8 1.8 2.2 2.3 3.7-2 .4-3.5.4-4.8-.3-1.2-.6-2.3-1.9-3-4.2 2.8-.5 4.4 0 5.5.8z"/><path d="M14.1 6a7 7 0 0 0-1.1 4c1.9-.1 3.3-.6 4.3-1.4 1-1 1.6-2.3 1.7-4.6-2.7.1-4 1-4.9 2z"/>',
}


def icon(name: str, size: int = 16, cls: str = "") -> str:
    return (f'<svg class="ico {cls}" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
            f'stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
            f'{ICONS.get(name, ICONS["leaf"])}</svg>')


def esc(s) -> str:
    return html.escape(str(s))


def load_css():
    css = (ASSETS_DIR / "styles.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# ------------------------------------------------------------------ sidebar
NAV = [
    ("WORKSPACE", [("views/overview.py", "Overview", ":material/grid_view:"),
                   ("views/crop_predictor.py", "Crop Predictor", ":material/psychiatry:"),
                   ("views/data_explorer.py", "Data Explorer", ":material/database:")]),
    ("INTELLIGENCE", [("views/model_performance.py", "Model Performance", ":material/bar_chart:"),
                      ("views/explainable_ai.py", "Explainable AI", ":material/auto_awesome:"),
                      ("views/pakistan_agriculture.py", "Pakistan Agriculture", ":material/map:")]),
    ("MANAGE", [("views/reports.py", "Reports", ":material/description:"),
                ("views/settings.py", "Settings", ":material/settings:")]),
]


def render_sidebar(workspace: str, model_name: str | None):
    with st.sidebar:
        st.markdown(
            f'<div class="brand"><div class="brand-mark">{icon("sprout", 22)}</div>'
            f'<div><div class="brand-name">AgriMaster <span>AI</span></div>'
            f'<div class="brand-sub">FIELD INTELLIGENCE</div></div></div>',
            unsafe_allow_html=True)
        for section, items in NAV:
            st.markdown(f'<div class="nav-section">{section}</div>', unsafe_allow_html=True)
            for path, label, ico in items:
                st.page_link(path, label=label, icon=ico)
        model_txt = f"Model: {esc(model_name)}" if model_name else "Models not loaded"
        st.markdown(
            f'<div class="side-foot"><div class="sf-title">{icon("pin", 14)} {esc(workspace)}</div>'
            f'<div class="sf-sub"><span class="dot"></span>{model_txt}</div></div>',
            unsafe_allow_html=True)


# ------------------------------------------------------------------ header
def top_bar(page: str, workspace: str, model_name: str | None = None):
    model_chip = (f'<span class="chip chip-soft">{icon("target", 13)} {esc(model_name)}</span>'
                  if model_name else "")
    st.markdown(
        f'<div class="topbar"><div class="crumbs">Workspace <span class="sep">›</span> '
        f'<b>{esc(page)}</b></div><div class="tb-right">'
        f'<span class="chip chip-soft">{icon("pin", 13)} Pakistan</span>{model_chip}'
        f'<span class="ws"><span class="dot"></span>{esc(workspace)}</span>'
        f'<span class="tb-icon">{icon("sprout", 16)}</span></div></div>',
        unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, subtitle: str):
    st.markdown(
        f'<div class="ph"><div class="eyebrow">{esc(eyebrow)}</div>'
        f'<h1 class="ph-title">{esc(title)}</h1><p class="ph-sub">{esc(subtitle)}</p></div>',
        unsafe_allow_html=True)


def header_with_actions(eyebrow: str, title: str, subtitle: str, n_actions: int = 1):
    """Render a page header with a right-aligned area. Returns the action column."""
    left, right = st.columns([4, 1.3 if n_actions == 1 else 2], vertical_alignment="center")
    with left:
        page_header(eyebrow, title, subtitle)
    return right


# ------------------------------------------------------------------ building blocks
def stat_cards(items: list[tuple[str, str, str, str]]):
    """items: (icon, label, value, caption)"""
    cells = "".join(
        f'<div class="stat"><div class="stat-head"><span class="stat-ico">{icon(i, 15)}</span>'
        f'{esc(l)}</div><div class="stat-val">{esc(v)}</div><div class="stat-cap">{esc(c)}</div></div>'
        for i, l, v, c in items)
    st.markdown(f'<div class="stats" style="--n:{len(items)}">{cells}</div>', unsafe_allow_html=True)


def card_title(title: str, subtitle: str = "", badge: str = ""):
    b = f'<span class="badge">{esc(badge)}</span>' if badge else ""
    sub = f'<div class="ct-sub">{esc(subtitle)}</div>' if subtitle else ""
    st.markdown(f'<div class="ct"><div><div class="ct-title">{esc(title)}</div>{sub}</div>{b}</div>',
                unsafe_allow_html=True)


def note(title: str, text: str, kind: str = "info"):
    ico = {"info": "info", "warn": "alert", "ok": "check"}.get(kind, "info")
    st.markdown(f'<div class="note note-{kind}">{icon(ico, 16)}<div><div class="note-title">{esc(title)}</div>'
                f'<div class="note-text">{text}</div></div></div>', unsafe_allow_html=True)


def empty_state(title: str, text: str):
    st.markdown(f'<div class="empty">{icon("sprout", 28)}<div class="empty-title">{esc(title)}</div>'
                f'<div class="empty-text">{esc(text)}</div></div>', unsafe_allow_html=True)


def bar_rows(rows: list[tuple[str, float, str]], max_value: float | None = None, highlight_first=True):
    """Compact labelled progress bars: (label, value, value_text)."""
    mx = max_value or max((r[1] for r in rows), default=1) or 1
    out = []
    for i, (label, val, txt) in enumerate(rows):
        pct = max(0.0, min(100.0, 100 * val / mx))
        cls = "br-fill first" if (i == 0 and highlight_first) else "br-fill"
        out.append(f'<div class="br"><div class="br-top"><span>{esc(label)}</span><b>{esc(txt)}</b></div>'
                   f'<div class="br-track"><div class="{cls}" style="width:{pct:.1f}%"></div></div></div>')
    st.markdown("".join(out), unsafe_allow_html=True)


def html_table(headers: list[str], rows: list[list[str]], raw_cols: tuple[int, ...] = ()):
    th = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = "".join("<tr>" + "".join(f"<td>{c if j in raw_cols else esc(c)}</td>" for j, c in enumerate(r)) + "</tr>"
                   for r in rows)
    st.markdown(f'<div class="tbl-wrap"><table class="tbl"><thead><tr>{th}</tr></thead>'
                f'<tbody>{body}</tbody></table></div>', unsafe_allow_html=True)


def pill(text: str, kind: str = "ok") -> str:
    return f'<span class="pill pill-{kind}">{esc(text)}</span>'


def missing_resource(msg: str):
    note("Required resource missing", esc(msg), kind="warn")
    st.stop()
