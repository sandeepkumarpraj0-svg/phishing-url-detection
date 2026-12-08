"""
Phishing URL Detection System - Interactive Web Application
Author: @Akanksha (B.Tech Semester 3 Mini Project)
Specification: PRD FR1-FR7, NFR1-NFR5 | Framework: Streamlit 1.66.0

Operational Principles:
1. Strict Offline Lexical Analysis: Never fetches, opens, or scrapes the entered URL.
8. Feature Extraction: Default model v2g uses canonical scheme+host+path (src/features_v3.py);
   legacy/baseline models process the raw string via src/features.py.
3. Three Verdict States:
   - Phishing: P(phish) > 0.60 (Red)
   - Legitimate: P(phish) < 0.40 (Green)
   - Needs review: 0.40 <= P(phish) <= 0.60 (Amber)
4. Plain-Language Reasons: Formatted strictly as '{feature_name} = {val} {direction}'
   using only the 17 real lexical features.
5. Honest Evaluation Transparency: Headline metrics are the locked-test numbers of v2g read
   from reports/phase7_locked_eval.json; the 5-fold CV numbers of model_final are optimistic.
   Example buttons from the 600 fresh dataset are explicitly labeled 'in training data'.
"""

from __future__ import annotations

import datetime
import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import src.db as src_db
from src.db import (
    find_active_queue_entry,
    get_queue_items,
    get_user_report_counts,
    get_verdict,
    init_db,
    insert_entry,
    update_review_status,
)
from src.features import extract_url_lexical_features, FEATURE_NAMES
from src.features_v3 import extract_url_lexical_features_v3
from src.reviewed_urls import REVIEW_TTL_DAYS, get_pending_user_reports, get_reviewed_entry

EVIDENCE_TYPE_OPTIONS = [
    "Chrome Safe Browsing warning",
    "OpenPhish listing",
    "VirusTotal result",
    "Official company site",
    "Other",
]


def get_active_db_path() -> Path:
    """Return the active SQLite review-queue path (supports PHISHING_DB_PATH override for testing)."""
    override = os.environ.get("PHISHING_DB_PATH")
    return Path(override) if override else src_db.DB_PATH

MODEL_FINAL_PATH = BASE_DIR / "models" / "model_final.pkl"
MODEL_BASE_PATH = BASE_DIR / "models" / "model.pkl"
MODEL_CANDIDATE_PATH = BASE_DIR / "models" / "model_candidate_v2g.pkl"
MODEL_V2G_PATH = BASE_DIR / "models" / "model_v2g.pkl"
MODEL_CARD_PATH = BASE_DIR / "models" / "MODEL_CARD.md"
MODEL_CARD_V2G_PATH = BASE_DIR / "models" / "MODEL_CARD_v2g.md"
LOCKED_EVAL_JSON = BASE_DIR / "reports" / "phase7_locked_eval.json"
VARIANTS2_JSON = BASE_DIR / "reports" / "phase7_variants2_results.json"

OPTION_V2G = "v2g (query-blind features, locked-test evaluated)"
OPTION_FINAL = "Final (legacy)"
OPTION_BASE = "Baseline"
OPTION_CANDIDATE = "Candidate"
CANDIDATE_UNAVAILABLE_NOTE = r"Candidate disabled — run src\retrain.py first."
CANDIDATE_SELECTED_CAPTION = (
    "This model was trained on reviewer-approved reports. Scores for reported URLs are not out-of-sample."
)
V2G_ACTIVE_CAPTION = (
    "This model ignores the query string, fragment, a leading www. and a trailing '/'. "
    "A URL is analysed as text only and is never fetched."
)


def get_models_dir() -> Path:
    """Return active models directory (PHISHING_MODELS_DIR env var or default models/)."""
    override = os.environ.get("PHISHING_MODELS_DIR")
    return Path(override) if override else (BASE_DIR / "models")


def get_active_v2g_path() -> Path:
    return get_models_dir() / "model_v2g.pkl"


def get_active_final_path() -> Path:
    return get_models_dir() / "model_final.pkl"


def get_active_base_path() -> Path:
    return get_models_dir() / "model.pkl"


def get_active_candidate_path() -> Path:
    """Return v2g candidate model path (PHISHING_CANDIDATE_MODEL_PATH override or PHISHING_MODELS_DIR/model_candidate_v2g.pkl)."""
    override = os.environ.get("PHISHING_CANDIDATE_MODEL_PATH")
    if override:
        p = Path(override)
        # Never allow loading the legacy Setup A candidate file from the app
        if p.name == "model_candidate.pkl":
            return get_models_dir() / "model_candidate_v2g.pkl"
        return p
    return get_models_dir() / "model_candidate_v2g.pkl"


def get_model_options(candidate_path: Optional[Path] = None) -> List[str]:
    """Return selectable model options with v2g first (default); include Candidate only when its artifact exists."""
    c_path = candidate_path if candidate_path is not None else get_active_candidate_path()
    options = [OPTION_V2G, OPTION_FINAL, OPTION_BASE]
    if c_path.exists():
        options.append(OPTION_CANDIDATE)
    return options


def resolve_model_runtime(
    model_choice: str,
    candidate_path: Optional[Path] = None,
) -> Tuple[Path, str, bool, bool, Callable[[str], Dict[str, Any]]]:
    """Map a sidebar selector choice to (model_path, description, is_candidate, is_v2g, feature_extractor)."""
    c_path = candidate_path if candidate_path is not None else get_active_candidate_path()
    if model_choice == OPTION_V2G:
        return (
            get_active_v2g_path(),
            "XGBoost v2g (Canonical scheme+host+path features_v3, locked-test evaluated)",
            False,
            True,
            extract_url_lexical_features_v3,
        )
    if model_choice == OPTION_CANDIDATE and c_path.exists():
        return (
            c_path,
            "XGBoost v2g Candidate (features_v3, retrained with approved feedback)",
            True,
            True,
            extract_url_lexical_features_v3,
        )
    if model_choice == OPTION_BASE or "Baseline" in model_choice:
        return (
            get_active_base_path(),
            "XGBoost Setup A (Trained exclusively on 2024 PhiUSIIL)",
            False,
            False,
            extract_url_lexical_features,
        )
    return (
        get_active_final_path(),
        "XGBoost Setup A (Legacy retrained with fresh feeds at W=50)",
        False,
        False,
        extract_url_lexical_features,
    )


def resolve_model_choice(
    model_choice: str,
    candidate_path: Optional[Path] = None,
) -> Tuple[Path, str, bool]:
    """Map a sidebar selector choice to (model_path, description, is_candidate)."""
    path, desc, is_cand, _, _ = resolve_model_runtime(model_choice, candidate_path)
    return path, desc, is_cand

MISSING_SCHEME_WARNING = (
    "Enter the full URL including http:// or https://. "
    "The model was trained on full URLs and gives unreliable results without a scheme."
)


def has_http_scheme(url: str) -> bool:
    """Return True only when the URL explicitly starts with http:// or https://."""
    return url.strip().lower().startswith(("http://", "https://"))


def compute_url_analysis(
    raw_url: str,
    pipeline,
    feature_names: List[str],
    active_model_path: Path,
    feature_extractor: Callable[[str], Dict[str, Any]] = extract_url_lexical_features,
    model_choice: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute prediction verdict and top SHAP contributors for a validated full URL."""
    feats_dict = feature_extractor(raw_url)
    df_one = pd.DataFrame([feats_dict])[feature_names]

    prob_phish = float(pipeline.predict_proba(df_one)[0, 1])
    verdict, pred_label = get_verdict(prob_phish)

    mtime_ns = active_model_path.stat().st_mtime_ns if active_model_path.exists() else None
    explainer = get_cached_tree_explainer(
        pipeline, feature_names, model_cache_key=(str(active_model_path), mtime_ns)
    )
    shap_values_raw = explainer(df_one)
    shap_vec = shap_values_raw.values[0]

    feat_contribs = []
    for fn in feature_names:
        f_val = float(df_one[fn].iloc[0])
        s_val = float(shap_vec[feature_names.index(fn)])
        feat_contribs.append((fn, f_val, s_val, abs(s_val)))

    feat_contribs.sort(key=lambda x: x[3], reverse=True)
    top_positive = [fc for fc in feat_contribs if fc[2] > 0][:3]
    top_negative = [fc for fc in feat_contribs if fc[2] < 0][:3]

    return {
        "url": raw_url,
        "prob_phish": prob_phish,
        "verdict": verdict,
        "pred_label": pred_label,
        "model_name": active_model_path.name,
        "model_choice": model_choice,
        "model_mtime_ns": mtime_ns,
        "top_positive": top_positive,
        "top_negative": top_negative,
    }


def compare_all_models_for_url(
    raw_url: str,
    candidate_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """
    Score `raw_url` across every available model option using its matching lexical
    extractor (zero network calls). Returns rows for the Compare all models table.
    """
    c_path = candidate_path if candidate_path is not None else get_active_candidate_path()
    rows: List[Dict[str, Any]] = []
    for opt in get_model_options(c_path):
        m_path, _, _, _, ext_fn = resolve_model_runtime(opt, c_path)
        if not m_path.exists():
            continue
        art = _load_model_artifact_cached(str(m_path), m_path.stat().st_mtime_ns)
        pipe = art["pipeline"]
        fnames = art["feature_names"]
        feats = ext_fn(raw_url)
        df_one = pd.DataFrame([feats])[fnames]
        prob = float(pipe.predict_proba(df_one)[0, 1])
        verdict, _ = get_verdict(prob)
        extractor_lbl = "features_v3 (query-blind)" if ext_fn is extract_url_lexical_features_v3 else "features (raw)"
        rows.append(
            {
                "Model": opt,
                "File": m_path.name,
                "Extractor": extractor_lbl,
                "P(phish)": f"{prob * 100:.2f}%",
                "prob_raw": prob,
                "Verdict": verdict,
            }
        )
    return rows


def render_analysis_result(
    analysis: Dict[str, Any],
    ui=st,
    current_model_choice: Optional[str] = None,
    comparison_rows: Optional[List[Dict[str, Any]]] = None,
    is_candidate_mode: Optional[bool] = None,
    db_path: Optional[Path] = None,
) -> None:
    """Render verdict (applying human-reviewed registry in Candidate mode), comparison table, SHAP, and Report form."""
    raw_url = analysis["url"]
    prob_phish = analysis["prob_phish"]
    verdict = analysis["verdict"]
    model_name = analysis["model_name"]
    top_positive = analysis["top_positive"]
    top_negative = analysis["top_negative"]

    active_db = db_path if db_path is not None else get_active_db_path()
    cand_active = (
        is_candidate_mode
        if is_candidate_mode is not None
        else (current_model_choice == OPTION_CANDIDATE)
    )
    review_info = get_reviewed_entry(raw_url, db_path=active_db)
    rev_status = review_info["status"]

    ui.markdown("---")
    ui.subheader("🎯 Classification Verdict")

    res_model_choice = analysis.get("model_choice")
    if current_model_choice is not None and res_model_choice is not None and res_model_choice != current_model_choice:
        ui.warning(f"Result is from {res_model_choice}; press Analyze URL to refresh")

    has_valid_review = rev_status == "valid"
    pending_info = get_pending_user_reports(raw_url, db_path=active_db)
    has_pending_override = (not has_valid_review) and pending_info["has_pending"]

    if rev_status == "expired":
        ui.info("Earlier review expired")

    res_col1, res_col2 = ui.columns([1, 2])

    with res_col1:
        if cand_active and has_valid_review:
            rev_label = review_info["label"]
            if rev_label == 1:
                ui.error("### 🚨 HUMAN-REVIEWED: PHISHING")
            else:
                ui.success("### ✅ HUMAN-REVIEWED: LEGITIMATE")
            ui.markdown(
                f"**Queue ID:** `#{review_info['queue_id']}` | "
                f"**Reviewer:** `{review_info['reviewer_name']}` | "
                f"**Review date:** `{review_info['review_date']}` | "
                f"applies until `{review_info['applies_until']}`"
            )
            ev_type = review_info.get("evidence_type")
            ev_note = review_info.get("evidence")
            if ev_type and ev_note:
                ui.caption(f"**Evidence ({ev_type}):** {ev_note}")
            elif ev_note:
                ui.caption(f"**Evidence:** {ev_note}")
            elif ev_type:
                ui.caption(f"**Evidence type:** {ev_type}")
            ui.metric("Model score (not used for this verdict)", f"{prob_phish * 100:.2f}%")
            ui.caption(f"Engine: `{model_name}`")
        elif has_pending_override:
            if cand_active and rev_status == "conflict":
                ui.warning("Conflicting reviews")
            if pending_info["conflict"]:
                ui.warning("Conflicting pending reports")
            ui.warning("### ⚠️ VERDICT: NEEDS REVIEW")
            ui.info(
                f"Reported by a user as {pending_info['reported_label_text']} "
                f"(queue #{pending_info['latest_id']}); awaiting reviewer decision"
            )
            ui.markdown(f"**Model verdict:** {verdict}")
            ui.metric("Model score", f"{prob_phish * 100:.2f}%")
            ui.caption(f"Engine: `{model_name}`")
        else:
            if cand_active and rev_status == "conflict":
                ui.warning("Conflicting reviews")
            if verdict == "Phishing":
                ui.error("### 🚨 VERDICT: PHISHING")
            elif verdict == "Legitimate":
                ui.success("### ✅ VERDICT: LEGITIMATE")
            else:
                ui.warning("### ⚠️ VERDICT: NEEDS REVIEW")

            ui.metric("Phishing Probability", f"{prob_phish * 100:.2f}%")
            ui.caption(f"Engine: `{model_name}`")

    with res_col2:
        ui.markdown("**Confidence Color Meter:**")
        meter_val = min(max(prob_phish, 0.0), 1.0)
        ui.progress(meter_val)
        ui.caption("🟢 Green: Legitimate (< 40%) | 🟡 Amber: Needs Review (40% - 60%) | 🔴 Red: Phishing (> 60%)")

        if cand_active and has_valid_review:
            if review_info["label"] == 0 and prob_phish > 0.60:
                ui.warning("Reviewer says legitimate, but the model says phishing: re-check the evidence")
        else:
            if not cand_active and has_valid_review:
                verdict_word = "phishing" if review_info["label"] == 1 else "legitimate"
                ui.info(f"This URL has a reviewer verdict ({verdict_word}); select Candidate to apply it")
            if verdict == "Needs review" and not has_valid_review and not has_pending_override:
                ui.info(
                    "💡 **Uncertainty Alert:** This URL falls in the ambiguous band (0.40 <= P <= 0.60). "
                    "Nothing was stored. Use the Report URL button to send it to the review queue.",
                    icon="🔍",
                )

    if comparison_rows:
        with ui.expander("Compare all models"):
            df_cmp = pd.DataFrame(comparison_rows)[["Model", "File", "Extractor", "P(phish)", "Verdict"]]
            ui.table(df_cmp)
            ui.caption("Note: One URL is an anecdote, not a rate.")

    # 4. Local SHAP Attribution Panel
    ui.markdown("---")
    ui.subheader("🔬 Local Feature Explainability (Top SHAP Contributors)")
    ui.caption("Reasons generated strictly from the 17 verified lexical features:")

    sh_col1, sh_col2 = ui.columns(2)
    with sh_col1:
        ui.markdown("**Top Factors Pushing Towards Phishing (Higher Risk):**")
        if top_positive:
            for fn, fv, sv, _ in top_positive:
                reason_text = format_feature_reason(fn, fv, sv)
                ui.markdown(f"- 🔴 {reason_text} *(SHAP: `+{sv:.3f}`)*")
        else:
            ui.write("None")

    with sh_col2:
        ui.markdown("**Top Factors Pushing Towards Legitimate (Lower Risk):**")
        if top_negative:
            for fn, fv, sv, _ in top_negative:
                reason_text = format_feature_reason(fn, fv, sv)
                ui.markdown(f"- 🟢 {reason_text} *(SHAP: `{sv:.3f}`)*")
        else:
            ui.write("None")

    # 5. User Feedback / Report URL Form
    ui.markdown("---")
    with ui.expander("📝 Report URL / Submit Correction to Review Queue"):
        ui.warning("Do not report URLs that contain personal tokens or IDs.")
        if has_valid_review:
            ui.info(f"already reviewed (#{review_info['queue_id']})")
        ui.markdown(
            "Submit this URL to the **Human-in-the-Loop Review Queue**. "
            "Approved corrections will be used in offline model retraining."
        )
        with ui.form("feedback_form"):
            fb_label = ui.radio(
                "Proposed Correction:",
                options=["Phishing (1)", "Legitimate (0)"],
                index=0 if verdict == "Legitimate" else 1,
                horizontal=True,
            )
            fb_comment = ui.text_input("Optional Rationale / Context:", placeholder="e.g., Legitimate company portal")
            fb_submit = ui.form_submit_button("Submit to Review Queue")

            if fb_submit:
                existing = find_active_queue_entry(raw_url, db_path=active_db)
                if existing is not None:
                    if existing.get("status") == "approved":
                        ui.info(
                            f"This URL is already in the review queue (ID #{existing['id']}) — already reviewed (#{existing['id']})."
                        )
                    else:
                        ui.info(f"This URL is already in the review queue (ID #{existing['id']})")
                elif has_valid_review:
                    ui.info(f"already reviewed (#{review_info['queue_id']})")
                else:
                    target_label = 1 if "Phishing" in fb_label else 0
                    rec_id = insert_entry(
                        url=raw_url,
                        confidence=prob_phish,
                        reported_label=target_label,
                        user_comment=fb_comment.strip() if fb_comment.strip() else None,
                        source="user_report",
                        status="pending",
                        reviewer_label=None,
                        db_path=active_db,
                    )
                    ui.success(
                        f"Submitted. The verdict above is unchanged. The model only changes after a reviewer approves the row, src/retrain.py is run and the candidate is promoted manually. (Queue ID: #{rec_id})"
                    )


def inspect_url_submission(
    raw_url: str,
    pipeline,
    feature_names: List[str],
    active_model_path: Path,
    feature_extractor: Callable[[str], Dict[str, Any]] = extract_url_lexical_features,
    ui=st,
) -> bool:
    """Validate URL scheme and render verdict/SHAP/feedback only when http:// or https:// is present."""
    if not has_http_scheme(raw_url):
        ui.warning(MISSING_SCHEME_WARNING)
        return False

    analysis = compute_url_analysis(
        raw_url,
        pipeline,
        feature_names,
        active_model_path,
        feature_extractor=feature_extractor,
    )
    render_analysis_result(analysis, ui=ui)
    return True


# =====================================================================
# CACHED MODEL & EXPLAINER LOADERS
# =====================================================================
@st.cache_resource(show_spinner=False)
def _load_model_artifact_cached(model_path_str: str, mtime_ns: int):
    return joblib.load(Path(model_path_str))


def load_model_artifact(model_path: Path):
    if not model_path.exists():
        st.error(f"Model file not found: {model_path.name}")
        st.stop()
    mtime_ns = model_path.stat().st_mtime_ns
    return _load_model_artifact_cached(str(model_path), mtime_ns)


@st.cache_resource(show_spinner=False)
def get_cached_tree_explainer(
    _pipeline,
    feature_names: List[str],
    model_cache_key: Optional[Tuple[str, Optional[int]]] = None,
):
    clf = _pipeline.named_steps["clf"]
    bg_df = pd.read_parquet(BASE_DIR / "data" / "processed" / "features_setup_a.parquet")[feature_names]
    bg_sample = bg_df.sample(n=100, random_state=42)
    return shap.TreeExplainer(clf, bg_sample)


def build_known_limits_markdown(
    locked_eval_path: Path = LOCKED_EVAL_JSON,
    variants2_path: Path = VARIANTS2_JSON,
) -> str:
    """Build Known Operational Limits text programmatically from saved JSON results (zero hand-typed numbers)."""
    if not locked_eval_path.exists():
        return (
            "**⚠️ Known Operational Limits:** Locked test results not yet available "
            "(`reports/phase7_locked_eval.json` not found)."
        )

    with open(locked_eval_path, "r", encoding="utf-8") as f:
        lock_data = json.load(f)

    def _p(v: Optional[float]) -> str:
        return f"{v * 100:.2f}%" if v is not None else "N/A"

    def _ci_str(d: Dict[str, Any], val_key: str = "point_estimate") -> str:
        return (
            f"{_p(d.get(val_key))} (95% CI: [{_p(d.get('ci_95_low'))}, {_p(d.get('ci_95_high'))}], "
            f"N={d['size']:,}, {d['num_domains']:,} domains)"
        )

    v2g_ev = lock_data.get("chosen_model_evaluation") or lock_data["reference_evaluations"].get("v2e")
    subs = v2g_ev["subtypes"]
    ol = v2g_ev["overall_legit"]
    mf_ev = lock_data["reference_evaluations"]["model_final"]
    mf_subs = mf_ev["subtypes"]

    anec_line = ""
    if variants2_path.exists():
        with open(variants2_path, "r", encoding="utf-8") as f:
            v2_data = json.load(f)
        g_anec = next(
            (a for a in v2_data.get("anecdote_urls", []) if a["url"] == "https://google.com/search?q=machine+learning"),
            None,
        )
        wa = next((a for a in v2_data.get("anecdote_urls", []) if "web.whatsapp.com" in a["url"]), None)
        if g_anec is not None and wa is not None:
            anec_line = (
                f"- **Confident errors outside triage:** Review triage only flags `0.40 <= P <= 0.60`, "
                f"so confident errors are not flagged. Two hand-picked examples (anecdotes, not rates) scored by `model_final`: "
                f"`{g_anec['url']}` scored **{_p(g_anec.get('p_model_final'))}** phishing (`v2g`: **{_p(g_anec.get('p_v2g'))}**) and "
                f"`{wa['url']}` scored **{_p(wa.get('p_model_final'))}** phishing (`v2g`: **{_p(wa.get('p_v2g'))}**), "
                "although both are legitimate. The headline rates are the locked-test numbers of the default model `v2g`, "
                "read from `reports/phase7_locked_eval.json`. Use Report URL for such cases.\n"
            )
    if not anec_line:
        anec_line = (
            "- **Confident errors outside triage:** Review triage only flags `0.40 <= P <= 0.60`, "
            "so confident errors are not flagged. The headline rates are the locked-test numbers of the default model `v2g`, "
            "read from `reports/phase7_locked_eval.json`. Use Report URL for such cases.\n"
        )

    return (
        "**⚠️ Known Operational Limits (`v2g` Locked-Test Evaluation, Threshold `0.50`):**\n"
        f"- **Locked-Test Subtype Rates (`reports/phase7_locked_eval.json`):** "
        f"Phishing recall **{_ci_str(subs['phishing'])}** | "
        f"Homepage FPR **{_ci_str(subs['homepage'])}** | "
        f"Deep-path FPR **{_ci_str(subs['deep_path'])}** | "
        f"Query FPR **{_ci_str(subs['query'])}** *(indicative only: {subs['query']['num_domains']} domains < 40)* | "
        f"Overall legit FPR **{_ci_str(ol, val_key='fpr')}**.\n"
        f"- **Legacy Model Comparison on Same Locked Set:** `model_final.pkl` scored "
        f"**{_p(mf_subs['homepage']['point_estimate'])}** homepage FPR and "
        f"**{_p(mf_subs['deep_path']['point_estimate'])}** deep-path FPR "
        f"(and **{_p(mf_subs['query']['point_estimate'])}** query FPR) on the same locked set, "
        "confirming its earlier 5-fold CV figures were optimistic.\n"
        "- **Time Shift:** Training phishing URLs come from PhreshPhish and historical PhiUSIIL while locked evaluation uses a later OpenPhish snapshot; evolving phishing patterns can cause temporal drift.\n"
        "- **Popular-Site Bias:** Locked legitimate homepages, deep paths, and query URLs come from Tranco ranks 1501-2000, so long-tail and small legitimate domains are not represented.\n"
        "- **Query-Blind Extraction (`v2g`):** v2g ignores the query string and fragment, so content hidden in the query is not seen (for example two different Google search queries receive the same score).\n"
        f"- **Reviewer Verdict Registry Scope:** Reviewed verdicts apply only to the exact URL (query kept), expire after {REVIEW_TTL_DAYS} days and do not generalise. Retraining with one reported URL changes the model only marginally. In this demo the reporter and the reviewer are the same person.\n"
        "- **Open User Reports:** Anyone can submit a report, so a pending report only triggers Needs review; it never sets a verdict. This demo has no rate limiting or user accounts.\n"
        + anec_line.rstrip("\n")
    )


def format_feature_reason(feat_name: str, feat_val: float, shap_val: float) -> str:
    """Formats plain-language reasons strictly from the 17 real lexical features."""
    direction = "pushes towards phishing" if shap_val > 0 else "pushes towards legitimate"
    if feat_name in ("has_https", "has_ip_address", "is_shortened", "has_suspicious_keyword", "is_common_tld"):
        val_str = str(int(feat_val))
    elif "ratio" in feat_name:
        val_str = f"{feat_val:.3f}"
    elif feat_name in ("url_length", "domain_length", "path_length", "tld_length") or feat_name.startswith("count_"):
        val_str = str(int(feat_val))
    else:
        val_str = f"{feat_val:.2f}"
    return f"`{feat_name} = {val_str}` {direction}"


def main() -> None:
    # Configure Streamlit page
    st.set_page_config(
        page_title="Phishing URL Detector | ML System",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Ensure database schema is initialized (never auto-seed demo rows at app start)
    db_path = get_active_db_path()
    init_db(db_path)

    # =====================================================================
    # SIDEBAR
    # =====================================================================
    with st.sidebar:
        st.markdown("### ⚙️ System Configuration")
        candidate_path = get_active_candidate_path()
        model_options = get_model_options(candidate_path)
        model_choice = st.radio(
            "Active Model Engine:",
            options=model_options,
            index=0,
            help="Default is v2g (query-blind features_v3, locked-test evaluated); legacy, baseline, and candidate models remain available.",
        )
        if not candidate_path.exists():
            st.caption(CANDIDATE_UNAVAILABLE_NOTE)

        active_model_path, active_model_desc, is_candidate, is_v2g, active_extractor = resolve_model_runtime(
            model_choice, candidate_path
        )

        artifact = load_model_artifact(active_model_path)
        pipeline = artifact["pipeline"]
        feature_names = artifact["feature_names"]

        st.caption(f"**Loaded:** `{active_model_path.name}`")
        if is_candidate:
            mtime_str = datetime.datetime.fromtimestamp(active_model_path.stat().st_mtime).strftime(
                "%Y-%m-%d %H:%M:%S"
            )
            st.caption(f"**Last modified:** `{mtime_str}`")
        st.caption(f"**Architecture:** {active_model_desc}")
        st.caption(f"**Features:** {len(feature_names)} URL-only lexical attributes")
        if is_v2g:
            st.caption(V2G_ACTIVE_CAPTION)
        if is_candidate:
            st.caption(CANDIDATE_SELECTED_CAPTION)

        with st.expander("What are these models?"):
            st.markdown(
                "- **`v2g` (default):** PhreshPhish + PhiUSIIL sample + format augmentation, blind to query/www./trailing slash, evaluated on the locked test.\n"
                "- **Final legacy:** PhiUSIIL + 600 fresh URLs.\n"
                "- **Baseline:** PhiUSIIL only.\n"
                "- **Candidate:** `v2g` plus reviewer-approved feedback, not promoted.\n\n"
                "*Different models give different scores for the same URL because they were trained on different data.*"
            )

        st.divider()
        st.markdown("### 🗂️ Reviewer Registry")
        reg_counts = get_user_report_counts(db_path=db_path)
        st.markdown(
            f"- **Approved phishing:** `{reg_counts['approved_phishing']}`\n"
            f"- **Approved legitimate:** `{reg_counts['approved_legitimate']}`\n"
            f"- **Pending user reports:** `{reg_counts['pending']}`"
        )
        st.caption("Exact-URL match only. This is a reviewed list, not model learning.")

        st.divider()
        st.markdown("### 📋 Threshold Policy")
        st.markdown(
            """
            - **Legitimate:** $P(\\text{phish}) < 0.40$
            - **Needs Review:** $0.40 \\le P(\\text{phish}) \\le 0.60$
            - **Phishing:** $P(\\text{phish}) > 0.60$
            """
        )
        st.info("Zero network connection made to target URLs. Offline string lexical parsing only.")

    # =====================================================================
    # MAIN TABS
    # =====================================================================
    st.title("🛡️ URL Phishing Detection & Explainability System")
    st.markdown(
        "A machine learning detection system evaluating URLs strictly via **17 URL-only lexical features** "
        "with human-in-the-loop uncertainty triage and local SHAP explainability."
    )

    tab1, tab2, tab3 = st.tabs([
        "🔍 Inspect URL",
        "📊 Reviewer Triage Queue",
        "📈 System Performance & Model Card",
    ])

    # =====================================================================
    # TAB 1: INSPECT URL
    # =====================================================================
    with tab1:
        # 1. Known Limits Notice Box (loaded dynamically from reports/phase7_locked_eval.json)
        st.warning(build_known_limits_markdown(), icon="ℹ️")

        if is_v2g:
            st.caption(V2G_ACTIVE_CAPTION)

        # 2. Example Buttons (Explicitly labeled "in training data")
        st.markdown("##### 📌 Test with Dataset Samples *(Labeled: in training data)*")
        col_ex1, col_ex2, col_ex3 = st.columns(3)

        if "url_input_val" not in st.session_state:
            st.session_state["url_input_val"] = ""

        if col_ex1.button("Sample Phishing (in training data)", width="stretch"):
            st.session_state["url_input_val"] = "https://spi32.com/"
        if col_ex2.button("Sample Legit Homepage (in training data)", width="stretch"):
            st.session_state["url_input_val"] = "https://cdn77.org/"
        if col_ex3.button("Sample Legit Deep Path (in training data)", width="stretch"):
            st.session_state["url_input_val"] = "https://www.google.com/search?q=machine+learning"

        # 3. User URL Input Form
        with st.form("inspect_form"):
            user_url = st.text_input(
                "Enter Full URL string to analyze:",
                value=st.session_state.get("url_input_val", ""),
                placeholder="e.g., https://example-secure-login.com/account/auth",
            )
            submit_btn = st.form_submit_button("Analyze URL", type="primary", width="stretch")

        if submit_btn and user_url.strip():
            raw_url = user_url.strip()
            if not has_http_scheme(raw_url):
                st.session_state["last_analysis"] = None
                st.warning(MISSING_SCHEME_WARNING)
            else:
                with st.spinner("Computing local TreeSHAP attributions..."):
                    st.session_state["last_analysis"] = compute_url_analysis(
                        raw_url,
                        pipeline,
                        feature_names,
                        active_model_path,
                        feature_extractor=active_extractor,
                        model_choice=model_choice,
                    )
        else:
            existing_analysis = st.session_state.get("last_analysis")
            if existing_analysis is not None:
                active_mtime = active_model_path.stat().st_mtime_ns if active_model_path.exists() else None
                if (
                    existing_analysis.get("model_choice") != model_choice
                    or existing_analysis.get("model_name") != active_model_path.name
                    or existing_analysis.get("model_mtime_ns") != active_mtime
                ):
                    with st.spinner("Updating verdict for newly selected model..."):
                        st.session_state["last_analysis"] = compute_url_analysis(
                            existing_analysis["url"],
                            pipeline,
                            feature_names,
                            active_model_path,
                            feature_extractor=active_extractor,
                            model_choice=model_choice,
                        )

        if st.session_state.get("last_analysis") is not None:
            current_analysis = st.session_state["last_analysis"]
            cmp_rows = compare_all_models_for_url(current_analysis["url"], candidate_path)
            render_analysis_result(
                current_analysis,
                ui=st,
                current_model_choice=model_choice,
                comparison_rows=cmp_rows,
                is_candidate_mode=is_candidate,
                db_path=db_path,
            )

    # =====================================================================
    # TAB 2: REVIEWER TRIAGE QUEUE
    # =====================================================================
    with tab2:
        st.subheader("📊 Human-in-the-Loop Review Queue Dashboard")
        st.markdown(
            "Queue for reviewing ambiguous automated predictions ($0.40 \\le P \\le 0.60$) "
            "and user-submitted correction reports. Approved rows feed `src/retrain.py`."
        )

        f_col1, f_col2, f_col3 = st.columns([1, 2, 1])
        with f_col1:
            queue_filter = st.selectbox(
                "Filter Queue by Status:",
                options=["pending", "approved", "rejected", "All"],
                index=0,
            )
        with f_col2:
            uncertain_toggle = st.checkbox("Show Only Uncertain Predictions (0.40 <= P <= 0.60)", value=False)
        with f_col3:
            show_archived = st.checkbox("Show archived", value=False)

        filter_val = None if queue_filter == "All" else queue_filter
        records = get_queue_items(
            status_filter=filter_val,
            uncertain_only=uncertain_toggle,
            include_archived=show_archived,
            db_path=db_path,
        )

        st.markdown(f"**Total Records:** `{len(records)}`")

        if records:
            for col_opt in ("evidence_type", "evidence", "reviewer_name"):
                for rec in records:
                    rec.setdefault(col_opt, None)
            df_display = pd.DataFrame(records)[
                [
                    "id",
                    "url",
                    "confidence",
                    "verdict",
                    "is_uncertain",
                    "reported_label",
                    "reviewer_label",
                    "reviewer_name",
                    "evidence_type",
                    "evidence",
                    "source",
                    "status",
                    "created_at",
                ]
            ]
            st.dataframe(df_display, width="stretch")

            st.markdown("#### ⚖️ Reviewer Action Terminal")
            with st.form("review_action_form"):
                r_col1, r_col2, r_col3 = st.columns([1, 1, 1])
                with r_col1:
                    item_ids = [r["id"] for r in records if r["status"] != "archived"]
                    selected_id = st.selectbox(
                        "Select Record ID to Review:",
                        options=item_ids,
                        index=None,
                        placeholder="Select a record ID",
                    )
                with r_col2:
                    action_choice = st.selectbox(
                        "Reviewer Decision:",
                        options=["Approve as Phishing (1)", "Approve as Legitimate (0)", "Reject/Discard", "Archive row"],
                        index=None,
                        placeholder="Select a decision",
                    )
                with r_col3:
                    apply_btn = st.form_submit_button("Commit Decision", type="primary")

                rev_col1, rev_col2, rev_col3 = st.columns([1, 1, 2])
                with rev_col1:
                    reviewer_name_val = st.text_input(
                        "Reviewer Name (required for approval):",
                        placeholder="e.g., Akanksha",
                    )
                with rev_col2:
                    evidence_type_val = st.selectbox(
                        "Evidence type:",
                        options=EVIDENCE_TYPE_OPTIONS,
                        index=None,
                        placeholder="Select evidence type",
                    )
                with rev_col3:
                    evidence_val = st.text_input(
                        "Evidence Note (required for approval):",
                        placeholder='e.g., "Chrome Safe Browsing warning", "listed in OpenPhish", "official site of the company"',
                    )

                if apply_btn and selected_id is not None and action_choice is not None:
                    clean_rev_name = reviewer_name_val.strip()
                    clean_evidence = evidence_val.strip()
                    if "Approve as Phishing" in action_choice or "Approve as Legitimate" in action_choice:
                        if evidence_type_val is None or not clean_rev_name or not clean_evidence:
                            st.error(
                                "Reviewer Name, Evidence type, and Evidence Note are required for phishing or legitimate approvals "
                                '(for example "Chrome Safe Browsing warning", "listed in OpenPhish", or "official site of the company").'
                            )
                        elif evidence_type_val == "Other" and len(clean_evidence) < 15:
                            st.error(
                                "For 'Other' evidence type, Evidence Note must be at least 15 characters long."
                            )
                        else:
                            target_lbl = 1 if "Approve as Phishing" in action_choice else 0
                            update_review_status(
                                selected_id,
                                status="approved",
                                reviewer_label=target_lbl,
                                evidence=clean_evidence,
                                reviewer_name=clean_rev_name,
                                db_path=db_path,
                                evidence_type=evidence_type_val,
                            )
                            lbl_word = "PHISHING (1)" if target_lbl == 1 else "LEGITIMATE (0)"
                            st.success(f"Record #{selected_id} approved as confirmed {lbl_word}.")
                            st.rerun()
                    elif action_choice == "Archive row":
                        update_review_status(
                            selected_id,
                            status="archived",
                            reviewer_label=None,
                            evidence=clean_evidence or None,
                            reviewer_name=clean_rev_name or None,
                            db_path=db_path,
                            evidence_type=evidence_type_val,
                        )
                        st.info(f"Record #{selected_id} archived (soft-deleted).")
                        st.rerun()
                    else:
                        update_review_status(
                            selected_id,
                            status="rejected",
                            reviewer_label=None,
                            evidence=clean_evidence or None,
                            reviewer_name=clean_rev_name or None,
                            db_path=db_path,
                            evidence_type=evidence_type_val,
                        )
                        st.warning(f"Record #{selected_id} discarded.")
                        st.rerun()
        else:
            st.info("No records currently match the selected filter criteria.")

    # =====================================================================
    # TAB 3: SYSTEM PERFORMANCE & MODEL CARD
    # =====================================================================
    with tab3:
        st.subheader("📈 System Performance & Academic Model Card")
        if LOCKED_EVAL_JSON.exists():
            with open(LOCKED_EVAL_JSON, "r", encoding="utf-8") as f:
                lock_data = json.load(f)
            chosen_ev = lock_data["chosen_model_evaluation"]
            subs = chosen_ev["subtypes"]
            st.markdown(
                f"> **Locked Test Set Evaluation (`{lock_data['chosen_variant']}`, Threshold `0.50`):** "
                f"{lock_data['criteria_verdict']['governance_statement']} "
                "(2,000-resample 95% bootstrap CIs from `reports/phase7_locked_eval.json`.)"
            )
            m_col1, m_col2, m_col3, m_col4 = st.columns(4)
            with m_col1:
                ph = subs["phishing"]
                st.metric("Locked Phishing Recall", f"{ph['point_estimate']*100:.2f}%")
                st.caption(f"95% CI [{ph['ci_95_low']*100:.2f}%, {ph['ci_95_high']*100:.2f}%] (N={ph['size']})")
            with m_col2:
                hm = subs["homepage"]
                st.metric("Locked Homepage FPR", f"{hm['point_estimate']*100:.2f}%")
                st.caption(f"95% CI [{hm['ci_95_low']*100:.2f}%, {hm['ci_95_high']*100:.2f}%] ({hm['num_domains']} doms)")
            with m_col3:
                dp = subs["deep_path"]
                st.metric("Locked Deep-Path FPR", f"{dp['point_estimate']*100:.2f}%")
                st.caption(f"95% CI [{dp['ci_95_low']*100:.2f}%, {dp['ci_95_high']*100:.2f}%] ({dp['num_domains']} doms)")
            with m_col4:
                qy = subs["query"]
                st.metric("Locked Query FPR", f"{qy['point_estimate']*100:.2f}%")
                st.caption(
                    f"95% CI [{qy['ci_95_low']*100:.2f}%, {qy['ci_95_high']*100:.2f}%] "
                    f"({qy['num_domains']} doms; indicative only)"
                )

        st.markdown("---")
        st.markdown("### 📄 Model Card (`models/MODEL_CARD_v2g.md`)")
        if MODEL_CARD_V2G_PATH.exists():
            st.markdown(MODEL_CARD_V2G_PATH.read_text(encoding="utf-8"))
        else:
            st.warning("Generated model card `models/MODEL_CARD_v2g.md` not found — run `python src/build_model_card_v2g.py`.")

        with st.expander("Legacy Model Card (`models/MODEL_CARD.md` — `model_final.pkl`)"):
            if MODEL_CARD_PATH.exists():
                st.markdown(MODEL_CARD_PATH.read_text(encoding="utf-8"))
            else:
                st.error("Legacy model card file not found.")


if __name__ == "__main__":
    main()
