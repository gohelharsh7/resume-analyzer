from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

from flask import Flask, flash, get_flashed_messages, redirect, render_template, request, session, url_for

from src.keywords import extract_tfidf_keywords
from src.resume_parser import parse_resume_pdf
from src.scoring import compute_match

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY", "dev-resume-analyzer-change-me")


def _ngram_range_from_choice(choice: str) -> Tuple[int, int]:
    if choice == "unigrams":
        return (1, 1)
    return (1, 2)


def _redirect_with_form_error(job_text: str, message: str):
    """Keep job text after validation/server errors; show message via flash."""
    session["job_text_value"] = job_text
    flash(message)
    return redirect(url_for("index"))


@app.route("/", methods=["GET"])
def index():
    # After successful analyze we land on /?analyzed=1 and read results from session.
    if request.args.get("analyzed") == "1":
        results = session.get("results")
        if not results:
            return redirect(url_for("index"))
        # Keep job description box empty on results view (user asked: JD bhi khali).
        return render_template(
            "index.html",
            results=results,
            error=None,
            job_text_value="",
        )

    # Plain GET: clear saved analysis (manual refresh target, new visit, or JS redirect after reload).
    session.pop("results", None)
    messages = get_flashed_messages()
    error = messages[0] if messages else None
    job_text_value = session.pop("job_text_value", "")
    return render_template("index.html", results=None, error=error, job_text_value=job_text_value)


@app.route("/analyze", methods=["POST"])
def analyze():
    resume_file = request.files.get("resume")
    job_text = request.form.get("job_text", "").strip()

    top_k = int(request.form.get("top_k", "20"))
    ngram_choice = request.form.get("ngram_choice", "bigrams")
    ngram_range = _ngram_range_from_choice(ngram_choice)

    cosine_weight = float(request.form.get("cosine_weight", "0.75"))
    cosine_weight = max(0.0, min(0.95, cosine_weight))
    coverage_weight = 1.0 - cosine_weight

    if not resume_file or not resume_file.filename:
        return _redirect_with_form_error(job_text, "Please upload a resume PDF.")
    if not job_text:
        return _redirect_with_form_error(
            job_text,
            "Please paste a job description in the right panel, then click Analyze again.",
        )

    try:
        resume_text = parse_resume_pdf(resume_file)
        if not resume_text or len(resume_text.strip()) < 50:
            return _redirect_with_form_error(
                job_text,
                "Resume text seems too short after PDF extraction. Try another PDF or OCR (scanned PDFs).",
            )

        result = compute_match(
            resume_text,
            job_text,
            top_k_keywords=top_k,
            keyword_ngram_range=ngram_range,
            cosine_weight=cosine_weight,
            coverage_weight=coverage_weight,
        )

        # Resume "skills-like" display (top keywords extracted from resume alone).
        resume_kw = extract_tfidf_keywords(resume_text, top_k=12, ngram_range=ngram_range)
        resume_skills = [kw for kw, _w in resume_kw]

        matched_set = set(result.matched_keywords)
        seen_kw: set[str] = set()
        raw_chart: List[tuple[str, float]] = []
        for kw, weight in result.job_keywords_with_weights:
            if kw in seen_kw:
                continue
            seen_kw.add(kw)
            raw_chart.append((kw, float(weight)))
            if len(raw_chart) >= 15:
                break

        max_w = max((w for _, w in raw_chart), default=0.0) or 1.0
        chart_items: List[Dict[str, Any]] = []
        for kw, w in raw_chart:
            chart_items.append(
                {
                    "keyword": kw,
                    "weight": w,
                    "display_score": round((w / max_w) * 100.0, 1),
                    "status": "Matched" if kw in matched_set else "Missing",
                }
            )

        results = {
            "match_score": float(result.match_score),
            "cosine_sim_pct": float(result.cosine_sim * 100.0),
            "keyword_coverage_pct": float(result.keyword_coverage * 100.0),
            "missing_keywords": result.missing_keywords,
            "matched_keywords": result.matched_keywords,
            "resume_skills": resume_skills,
            "chart_items": chart_items,
        }
        session["results"] = results
        return redirect(url_for("index", analyzed=1))
    except Exception as e:
        return _redirect_with_form_error(job_text, str(e))


if __name__ == "__main__":
    # Run local dev server
    app.run(host="127.0.0.1", port=8501, debug=True)
