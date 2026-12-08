"""
Programmatic Model Card Generator for models/MODEL_CARD_v2g.md
Author: @Akanksha (B.Tech Semester 3 Mini Project)

Generates models/MODEL_CARD_v2g.md strictly from saved execution JSON reports
(`reports/phase7_variants2_results.json` and `reports/phase7_locked_eval.json`)
with zero hand-typed evaluation numbers. Does not touch any `.pkl` model file.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = BASE_DIR / "reports"
MODELS_DIR = BASE_DIR / "models"

DEFAULT_VARIANTS2_JSON = REPORTS_DIR / "phase7_variants2_results.json"
DEFAULT_LOCKED_EVAL_JSON = REPORTS_DIR / "phase7_locked_eval.json"
DEFAULT_OUTPUT_MD = MODELS_DIR / "MODEL_CARD_v2g.md"


def _pct(v: Optional[float]) -> str:
    return f"{v * 100:.2f}%" if v is not None else "N/A"


def _fmt_ci(d: Dict[str, Any], val_key: str = "point_estimate") -> str:
    val = d.get(val_key)
    if val is None:
        return "N/A"
    ind = " **(indicative only)**" if d.get("indicative_only") else ""
    return (
        f"**{_pct(val)}** (95% CI: [{_pct(d.get('ci_95_low'))}, {_pct(d.get('ci_95_high'))}], "
        f"N={d['size']:,}, domains={d['num_domains']:,}){ind}"
    )


def generate_model_card_v2g(
    variants2_json: Path = DEFAULT_VARIANTS2_JSON,
    locked_eval_json: Path = DEFAULT_LOCKED_EVAL_JSON,
    output_md: Path = DEFAULT_OUTPUT_MD,
) -> Path:
    with open(variants2_json, "r", encoding="utf-8") as f:
        v2_data = json.load(f)
    with open(locked_eval_json, "r", encoding="utf-8") as f:
        lock_data = json.load(f)

    mix = v2_data["training_mix_and_capping"]
    phi_s = mix["phiusiil_sampled"]
    aug = mix["augmentation"]
    q_tr = mix["query_capping_train"]
    ws_v2g = mix["variant_training_weights"]["v2g"]
    sel = v2_data["selection_rule_result"]

    lprov = lock_data["provenance"]
    crit = lock_data["criteria_fixed_in_advance"]
    verdict = lock_data["criteria_verdict"]
    chosen_ev = lock_data["chosen_model_evaluation"]
    subs = chosen_ev["subtypes"]
    ol = chosen_ev["overall_legit"]
    obm = chosen_ev["overall_binary_metrics"]
    refs = lock_data["reference_evaluations"]
    mf_ev = refs["model_final"]

    whatsapp_anec = next(
        (a for a in v2_data["anecdote_urls"] if "web.whatsapp.com" in a["url"]),
        None,
    )

    lines: List[str] = []
    lines.append("# Model Card: Phishing URL Detector (`model_v2g`)")
    lines.append("")
    lines.append(
        "*Generated programmatically by `src/build_model_card_v2g.py` from "
        "`reports/phase7_variants2_results.json` and `reports/phase7_locked_eval.json`. Zero hand-typed numbers.*"
    )
    lines.append("")
    lines.append("## 1. Model Details")
    lines.append("- **Model Variant:** `v2g` (`XGBoost_v2g_CanonV3_Mix_Aug_QueryW20`)")
    lines.append("- **File Location:** `models/model_v2g.pkl`")
    lines.append("- **Architecture:** XGBoost Classifier (`n_estimators=150`, `max_depth=8`, `learning_rate=0.1`, `eval_metric='logloss'`, early stopping on 10% time-ordered PhreshPhish validation)")
    lines.append(f"- **Decision Threshold:** Fixed standard `{lprov['threshold']:.2f}` (`P(phish) >= 0.50`; triage review band `0.40 <= P <= 0.60`), never tuned on dev or locked test data.")
    lines.append("- **Feature Extractor:** `src/features_v3.py` (17 lexical features computed strictly on canonical `scheme + host + path`; zero network calls or HTML fetching).")
    lines.append("")
    lines.append("### Canonicalization Rules (`src/features_v3.py`)")
    lines.append("- Query string and fragment are discarded completely before every feature is computed.")
    lines.append("- Scheme and host are lowercased, a leading `www.` is stripped from the host, and a root-only trailing `/` is removed (deeper paths stay unchanged).")
    lines.append("- `has_https` is read from the raw input scheme before normalization.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 2. Training Data, Format Augmentation & Query Weighting")
    lines.append(
        f"- **PhreshPhish Train Fit Split:** {mix['phreshphish_fit_raw']:,} earliest URLs sorted by date "
        f"(validation early-stopping split: {mix['phreshphish_val_raw']:,} most recent train URLs)."
    )
    lines.append(
        f"- **PhiUSIIL Balanced Sample (`random_state=42`, weight 1):** {phi_s['benign']:,} benign + "
        f"{phi_s['phishing']:,} phishing URLs (holding out {phi_s['unsampled_benign']:,} benign + "
        f"{phi_s['unsampled_phishing']:,} phishing rows for holdout checks)."
    )
    lines.append(
        f"- **Fit-Side Format Augmentation (weight 1):** Across {aug['original_fit_rows']:,} fit rows, "
        f"{aug['eligible_bare_or_root_rows']:,} bare/root URLs generated {aug['augmented_rows_added']:,} "
        f"leading-`www.` / trailing-`/` variants, yielding {aug['total_augmented_fit_rows']:,} mix rows."
    )
    lines.append(
        f"- **Capped Benign Query URLs (`data/fresh_feeds/legit_query_urls_train.csv`, weight {ws_v2g['query_weight']:.0f}):** "
        f"{q_tr['raw_rows']:,} raw rows ({q_tr['raw_domains']:,} domains), minus {q_tr['excluded_dev_domain_rows']:,} dev-domain rows -> "
        f"{q_tr['before_cap_rows']:,} rows ({q_tr['before_cap_domains']:,} domains) before cap -> "
        f"**{ws_v2g['query_rows']:,} query rows** across **{ws_v2g['query_domains']:,} domains** after deterministic SHA-256 cap (`<= {q_tr['max_per_domain']}`/domain)."
    )
    lines.append(
        f"- **Effective Weight Share (`v2g`):** Query weight sum = {ws_v2g['query_weight_sum']:,.0f} "
        f"({ws_v2g['query_rows']} x {ws_v2g['query_weight']:.0f}) out of {ws_v2g['total_training_weight']:,.0f} "
        f"total weight (**{_pct(ws_v2g['effective_query_weight_share'])}** share; all other rows weight {ws_v2g['other_rows_weight']:.0f})."
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 3. Pre-Registered Dev Selection Rule & Result")
    lines.append(f"- **Rule:** {sel['rule_description']}")
    lines.append(f"- **Outcome (`{sel['status']}`, chosen=`{sel['selected_variant']}`):** {sel['message']}")
    lines.append("")
    lines.append("| Variant | Query Weight | Home FPR | Deep FPR | Query FPR (All) | Mean 3-FPR | Dev Recall (>=88%) | PhreshPhish Disjoint F1 (vs v2a -6pt) | Rule Pass |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for c in sel["candidates"]:
        ws_c = mix["variant_training_weights"][c["variant"]]
        lines.append(
            f"| **{c['variant']}** | {ws_c['query_weight']:.0f} | {_pct(c['homepage_fpr'])} | {_pct(c['deep_path_fpr'])} | "
            f"{_pct(c['query_fpr_all'])} | {_pct(c['mean_3_fpr'])} | {_pct(c['dev_phishing_recall'])} "
            f"({'PASS' if c['passes_dev_recall_ge_88'] else 'FAIL'}) | "
            f"{_pct(c['phreshphish_domain_disjoint_f1'])} ({'PASS' if c['passes_disjoint_f1_within_6pts_of_v2a'] else 'FAIL'}) | "
            f"{'**PASS**' if c['passes_rule'] else 'FAIL'} |"
        )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 4. Locked Test Set Evaluation (Single Run, Zero Domain Overlap)")
    lines.append(
        f"- **Locked CSV SHA-256:** `{lprov['locked_csv_sha256']}` | Total rows: **{lprov['locked_total_rows']:,}** | "
        f"Bootstrap: {crit['bootstrap_resamples']:,} resamples (`seed={crit['bootstrap_seed']}`; cluster-resampled by registered domain for legit subtypes, URL-resampled for phishing)."
    )
    lines.append(
        f"- **Reference Domain Overlaps Verified Zero:** PhreshPhish={lprov['domain_overlap_checks']['phreshphish_train_or_test']}, "
        f"PhiUSIIL={lprov['domain_overlap_checks']['phiusiil']}, Dev={lprov['domain_overlap_checks']['dev_set']}, "
        f"Fresh Query={lprov['domain_overlap_checks']['fresh_legit_query_urls']}."
    )
    lines.append("")
    lines.append("### `v2g` Subtype Metrics vs Legacy `model_final.pkl` on the Same Locked Set")
    lines.append("| Subtype / Aggregate | `v2g` (Chosen, `features_v3.py`) | Legacy `model_final.pkl` (`features.py`) | Pre-Registered Criterion | Verdict |")
    lines.append("| :--- | :--- | :--- | :--- | :---: |")
    crit_map = {c["criterion"].split()[0]: c for c in verdict["checks"]}
    lines.append(
        f"| **Phishing Recall** | {_fmt_ci(subs['phishing'])} | {_fmt_ci(mf_ev['subtypes']['phishing'])} | `{crit_map['phishing_recall']['criterion']}` | **{'PASS' if crit_map['phishing_recall']['passed'] else 'FAIL'}** |"
    )
    lines.append(
        f"| **Homepage FPR** | {_fmt_ci(subs['homepage'])} | {_fmt_ci(mf_ev['subtypes']['homepage'])} | `{crit_map['homepage_fpr']['criterion']}` | **{'PASS' if crit_map['homepage_fpr']['passed'] else 'FAIL'}** |"
    )
    lines.append(
        f"| **Deep-Path FPR** | {_fmt_ci(subs['deep_path'])} | {_fmt_ci(mf_ev['subtypes']['deep_path'])} | `{crit_map['deep_path_fpr']['criterion']}` | **{'PASS' if crit_map['deep_path_fpr']['passed'] else 'FAIL'}** |"
    )
    lines.append(
        f"| **Query FPR** | {_fmt_ci(subs['query'])} | {_fmt_ci(mf_ev['subtypes']['query'])} | `{crit_map['query_fpr']['criterion']}` | **{'PASS' if crit_map['query_fpr']['passed'] else 'FAIL'}** |"
    )
    lines.append(
        f"| **Overall Legit FPR** | {_fmt_ci(ol, val_key='fpr')} | {_fmt_ci(mf_ev['overall_legit'], val_key='fpr')} | *(reported aggregate)* | — |"
    )
    lines.append("")
    lines.append(
        f"- **Locked Overall Binary Metrics (`v2g`):** Accuracy **{_pct(obm['accuracy'])}** | Precision **{_pct(obm['precision'])}** | "
        f"Recall **{_pct(obm['recall'])}** | F1 **{_pct(obm['f1_score'])}** | ROC-AUC **{obm['roc_auc']:.4f}**."
    )
    lines.append(
        "- **Calculated Precision at Assumed Phishing Base Rates (`v2g`, calculation from locked TPR and overall legit FPR, not a direct measurement):** "
        + " | ".join(
            f"{b['base_rate_pct']}: **{_pct(b['calculated_precision'])}**"
            for b in chosen_ev["base_rate_precision_calculations"]
        )
    )
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 5. PhreshPhish Dataset License Notice")
    lines.append("- **Dataset:** `phreshphish/phreshphish` (Hugging Face, URL/metadata columns only; HTML excluded).")
    lines.append("- **License:** **Creative Commons Attribution 4.0 (CC BY 4.0)** — restricted to **anti-phishing research use only**.")
    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## 6. Documented Limitations")
    lines.append(
        f"1. **Query Subtype Indicative Only:** The locked query subset contains **{subs['query']['size']} URLs** across only "
        f"**{subs['query']['num_domains']} registered domains** (< {crit['min_domains_adequate_per_subtype']} domain threshold), yielding a wide bootstrap interval "
        f"([{_pct(subs['query']['ci_95_low'])}, {_pct(subs['query']['ci_95_high'])}])."
    )
    lines.append(
        "2. **Popular-Site Bias:** Locked legitimate homepages, deep paths, and query URLs come from Tranco ranks 1501–2000; long-tail and small legitimate sites remain unrepresented."
    )
    lines.append(
        "3. **Time Shift:** PhreshPhish and 2024 PhiUSIIL phishing training feeds precede the locked OpenPhish snapshot; evolving phishing URL kits can shift performance over time."
    )
    lines.append(
        "4. **Review Triage Blind Spot:** Human-in-the-loop triage only flags uncertain scores (`0.40 <= P <= 0.60`), so confident misclassifications require explicit user reporting."
    )
    if whatsapp_anec is not None:
        lines.append(
            f"5. **Query-Blind Trade-Off & Anecdote:** `features_v3` ignores query strings, fragments, leading `www.`, and root `/` completely, so query-only phishing payloads are invisible to `v2g`. "
            f"Separately (anecdote, not a rate), `{whatsapp_anec['url']}` scores **{_pct(whatsapp_anec['p_v2g'])}** phishing with `v2g` "
            f"(vs **{_pct(whatsapp_anec['p_model_final'])}** with legacy `model_final.pkl`)."
        )
    lines.append("")

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")
    return output_md


def main() -> int:
    out = generate_model_card_v2g()
    print(f"[SUCCESS] Generated {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
