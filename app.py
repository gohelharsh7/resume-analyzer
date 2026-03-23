import hashlib
import os
from typing import Tuple

import plotly.graph_objects as go
import streamlit as st

from src.keywords import extract_tfidf_keywords
from src.resume_parser import parse_resume_pdf
from src.scoring import compute_match


def _ngram_range_from_ui(choice: str) -> Tuple[int, int]:
    if choice == "1 (unigrams)":
        return (1, 1)
    if choice == "1-2 (unigrams+bigrams)":
        return (1, 2)
    return (1, 3)


st.set_page_config(page_title="AI Resume Analyzer", layout="wide")


st.title("AI-Powered Resume Analyzer")
st.markdown(
    "Upload your **Resume (PDF)** and paste a **Job Description**. "
    "The app computes a **Match Score (%)** and shows missing keywords/skills."
)


with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Top keywords from Job", 5, 40, 20, 1)
    ngram_choice = st.selectbox(
        "Keyword n-grams",
        ["1 (unigrams)", "1-2 (unigrams+bigrams)", "1-3 (unigrams+bigrams+trigrams)"],
        index=1,
    )
    ngram_range = _ngram_range_from_ui(ngram_choice)

    cosine_weight = st.slider("Cosine similarity weight", 0.5, 0.95, 0.75, 0.01)
    coverage_weight = 1.0 - cosine_weight

    st.divider()
    st.caption("Tip: For best results, use an English resume/job description.")


left_col, right_col = st.columns(2)

with left_col:
    resume_file = st.file_uploader("Upload Resume (PDF)", type=["pdf"])

with right_col:
    job_text = st.text_area(
        "Job Description (paste text)",
        height=280,
        placeholder="Paste the job description here...",
    )


analyze_clicked = st.button("Analyze", type="primary", use_container_width=True)

def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_signature(
    resume_file,
    job_text: str,
    top_k: int,
    ngram_choice: str,
    cosine_weight: float,
) -> str:
    resume_bytes = resume_file.getvalue() if resume_file is not None else b""
    job_bytes = (job_text or "").encode("utf-8", errors="ignore")
    return f"{_sha256_hex(resume_bytes)}|{_sha256_hex(job_bytes)}|{top_k}|{ngram_choice}|{cosine_weight:.2f}"


# Session state: outputs only show for the latest “Analyze” input signature.
st.session_state.setdefault("analysis_result", None)
st.session_state.setdefault("resume_skills", [])
st.session_state.setdefault("active_signature", None)

current_signature = _make_signature(resume_file, job_text, top_k, ngram_choice, cosine_weight)

if (not analyze_clicked) and current_signature != st.session_state.get("active_signature"):
    st.session_state.analysis_result = None
    st.session_state.resume_skills = []


def _dedup_preserve_order(items):
    seen = set()
    out = []
    for x in items:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def render_results(result, resume_skills):
    st.subheader(f"Match Score: {result.match_score:.1f}%")
    st.progress(int(result.match_score))

    c1, c2, c3 = st.columns(3)
    c1.metric("Cosine Similarity", f"{result.cosine_sim * 100.0:.1f}%")
    c2.metric("Keyword Coverage", f"{result.keyword_coverage * 100.0:.1f}%")
    c3.metric("Skills missing (count)", str(len(result.missing_keywords)))

    tab1, tab2, tab3 = st.tabs(["Overview", "Missing Keywords", "Charts"])

    missing_keywords = _dedup_preserve_order(result.missing_keywords)
    matched_keywords = _dedup_preserve_order(result.matched_keywords)

    with tab1:
        st.markdown("### Resume Top Keywords (skills-like signals)")
        if resume_skills:
            st.write(", ".join(resume_skills))
        else:
            st.info("Could not extract enough text to identify resume keywords.")

        st.markdown("### Matched Job Keywords")
        if matched_keywords:
            st.write(", ".join(matched_keywords[:25]))
        else:
            st.write("No significant overlaps found. Consider adjusting keyword settings or check resume parsing.")

    with tab2:
        st.markdown("### Missing Job Keywords / Skills")
        if missing_keywords:
            st.write("These appear in the job description but not in the resume (technical keyword filtering + n-gram matching).")
            cols = st.columns(2)
            half = (len(missing_keywords) + 1) // 2
            with cols[0]:
                for kw in missing_keywords[:half]:
                    st.write(f"- {kw}")
            with cols[1]:
                for kw in missing_keywords[half:]:
                    st.write(f"- {kw}")
        else:
            st.success("Nice! No major missing keywords found for the selected keyword settings.")

    with tab3:
        st.markdown("### Keyword coverage chart")
        st.caption(
            "Bars use a **0–100 scale** (job-keyword TF‑IDF normalized to the strongest term in this list — "
            "easier to read than raw values like 0.009). "
            "**Green ✓** = phrase appears in your resume; **red ✗** = add it if relevant."
        )
        legend_col1, legend_col2 = st.columns(2)
        with legend_col1:
            st.markdown(":green[**● Matched**] — in resume")
        with legend_col2:
            st.markdown(":red[**● Missing**] — not in resume")

        matched_set = set(matched_keywords)

        seen = set()
        chart_terms: list[tuple[str, float]] = []
        for kw, weight in result.job_keywords_with_weights:
            if kw in seen:
                continue
            seen.add(kw)
            chart_terms.append((kw, float(weight)))
            if len(chart_terms) >= 15:
                break

        if chart_terms:
            max_w = max(w for _, w in chart_terms) or 1.0
            rows: list[tuple[str, float, float, bool]] = []
            for kw, w in chart_terms:
                rel = (w / max_w) * 100.0
                rows.append((kw, rel, w, kw in matched_set))
            # Horizontal bars: smallest at bottom, largest at top
            rows.sort(key=lambda r: r[1])

            ys = [r[0] for r in rows]
            xs = [r[1] for r in rows]
            raw_ws = [r[2] for r in rows]
            colors = ["#2ecc71" if r[3] else "#e74c3c" for r in rows]
            bar_text = [f"{'✓ ' if r[3] else '✗ '}{r[1]:.0f}" for r in rows]

            fig = go.Figure(
                data=[
                    go.Bar(
                        x=xs,
                        y=ys,
                        orientation="h",
                        marker_color=colors,
                        marker_line_width=0,
                        text=bar_text,
                        textposition="outside",
                        cliponaxis=False,
                        hovertemplate=(
                            "<b>%{y}</b><br>"
                            "Display score: %{x:.1f} / 100<br>"
                            "Raw TF-IDF: %{customdata:.5f}<extra></extra>"
                        ),
                        customdata=raw_ws,
                    )
                ]
            )
            fig.update_layout(
                template="plotly_dark",
                title=dict(text="Keyword coverage chart", font=dict(size=16)),
                xaxis_title="Relative importance (0 – 100)",
                yaxis_title=None,
                height=max(280, 72 + 56 * len(rows)),
                margin=dict(l=12, r=88, t=52, b=52),
                showlegend=False,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(30,35,55,0.35)",
                bargap=0.35,
            )
            fig.update_xaxes(
                range=[0, 100],
                dtick=20,
                gridcolor="rgba(255,255,255,0.08)",
                tickfont=dict(size=12),
                title_font=dict(size=12),
            )
            fig.update_yaxes(
                tickfont=dict(size=14),
                gridcolor="rgba(255,255,255,0.04)",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Not enough job keywords to chart. Try a longer job description or increase “Top keywords”.")


if analyze_clicked:
    if resume_file is None:
        st.error("Please upload a resume PDF.")
        st.stop()
    if not job_text or not job_text.strip():
        st.error("Please paste a job description.")
        st.stop()

    try:
        progress = st.progress(0, text="Starting...")
        status = st.empty()

        # 1) Prepare NLP resources.
        status.text("Preparing NLP resources...")
        progress.progress(5)
        # NLTK corpora are downloaded lazily inside nlp_utils as needed.

        # 2) Parse resume PDF.
        status.text("Extracting text from resume PDF...")
        progress.progress(20)
        resume_text = parse_resume_pdf(resume_file)
        if not resume_text or len(resume_text.strip()) < 50:
            st.warning("Resume text seems too short after PDF extraction. Try another PDF or OCR.")
            progress.progress(35)

        # 3) Compute match & missing keywords.
        status.text("Computing match score and keyword coverage...")
        progress.progress(70)
        result = compute_match(
            resume_text,
            job_text,
            top_k_keywords=top_k,
            keyword_ngram_range=ngram_range,
            cosine_weight=cosine_weight,
            coverage_weight=coverage_weight,
        )

        # 4) Extract resume "skills" (top keywords from resume) for display.
        status.text("Extracting resume top keywords...")
        progress.progress(88)
        resume_keywords = extract_tfidf_keywords(resume_text, top_k=12, ngram_range=ngram_range)
        resume_skills = [kw for kw, _w in resume_keywords]

        progress.progress(100, text="Done")

        # Store outputs in session_state. Rendering happens below (only for the active signature).
        st.session_state.analysis_result = result
        st.session_state.resume_skills = resume_skills
        st.session_state.active_signature = current_signature

    except OSError as e:
        # NLTK data/corpora missing usually raises LookupError, but keep OSError handling generic.
        st.error(
            "NLP/PDF resources are missing or could not be loaded.\n\n"
            f"Details: {e}"
        )
    except Exception as e:
        st.exception(e)


# Render only for the active “Analyze” signature (prevents stale output after refresh/new upload).
result_to_render = st.session_state.get("analysis_result")
if result_to_render is not None and st.session_state.get("active_signature") == current_signature:
    render_results(result_to_render, st.session_state.get("resume_skills", []))

