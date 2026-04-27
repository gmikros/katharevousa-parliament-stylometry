"""
Kruskal-Wallis omnibus tests + Dunn's post-hoc (Holm-Bonferroni) for party-level
z-score claims in the Echoes of Transition manuscript (JLP submission).

Purpose
-------
Addresses the reviewer comment:
    "You make many claims about party differences using z-scores with no
     significance tests reported. ... add simple omnibus tests (Kruskal-Wallis
     across parties for each main feature, reported in a compact table or
     footnote)."

What it does
------------
1) Loads the same Data.xlsx used by `Diachronic Parliament_topic_adjusted_emms.py`.
2) Applies the *identical* row-exclusion filters and party rename map so the
   analytic sample matches the paper exactly (n = 646 across 5 parties).
3) For each feature used in the figures that make party-level z-score claims
   (Figure 3, Figure 5, Figure 6, and the POS paragraph in the Morphological
   analysis section), computes:
        - Kruskal-Wallis H, df, p
        - n and per-party n
        - Effect sizes: epsilon-squared (primary) and eta-squared_H
        - Holm-Bonferroni adjusted p *within feature family*
        - Dunn's post-hoc pairwise (z, raw p, Holm-adjusted p) -- only for
          features whose family-adjusted omnibus p < 0.05.
4) Writes:
        kw_omnibus_by_feature.csv              -- one row per feature
        dunn_posthoc_all_pairs.csv             -- long-format pairwise contrasts
        kw_manifest.json                       -- filters applied, n's, feats
        Appendix_A_Statistical_testing_results.docx
                                               -- ready-to-paste manuscript
                                                  appendix with Tables A1-A5
                                                  and a short closing note.

Dependencies
------------
Only uses packages already present in the project environment:
    pandas, numpy, scipy, statsmodels (for Holm), python-docx, openpyxl.
(Dunn's test is implemented inline; scikit-posthocs is NOT required.)
"""

# =====================
# ====== CONFIG =======
# =====================
from pathlib import Path

# Input / Output -- adjust to wherever Data.xlsx and your outputs live.
DATA_XLSX = Path(r"data/Data.xlsx")
SHEET_NAME = None  # None = auto-pick first sensible sheet
OUTDIR = Path(r"outputs/statistical_tests")

# Column name mapping -- same defaults as the EMM script
COLS = {
    "party": "party",
    "topic": "topic",
    "mp":    "Submitter",
    "length":"n_tokens",
    "ki":    "kv_index",
    "complexity": None,   # build from components if absent (matches EMM script)
    "sentiment":  "sent_score",
}

# Row-exclusion filters -- copied verbatim from the EMM script so the analytic
# sample is identical to the one used for the figures in the manuscript.
EXCLUDE_ROWS = [
    {"column": "topic", "values": ["outliers"], "case_insensitive": True, "match": "exact"},
    {"column": "party", "values": ["nan", "Unknown", "Ε.Δ.Α.", "Κόμμα Σοσιαλιστικής Πρωτοβουλίας"],
     "case_insensitive": True, "match": "exact"},
    {"column": "topic", "values": ["nan", "Unknown"], "case_insensitive": True, "match": "exact"},
]

# Party label mapping (Greek -> English abbreviations)
PARTY_RENAME = {
    "Νέα Δημοκρατία": "ND",
    "ΠΑ.ΣΟ.Κ": "PASOK",
    "Ε.ΔΗ.Κ.": "EDHK",
    "ΚΚΕ": "KKE",
    "ΚΚΕ (εσωτ.)": "KKE Interior",
}

PARTY_ORDER = ["ND", "PASOK", "EDHK", "KKE", "KKE Interior"]

# Feature families -- mirrors what appears in the figures / text
STYLISTIC_FEATURES = {
    # column name -> display label (matches Figure 5 radar labels)
    "n_tokens":                   "Question length",
    "composite_complexity_index": "Syntactic complexity",
    "L_MTLD":                     "Lexical diversity (MTLD)",
    "kv_index":                   "Katharevousa features",
    "sent_score":                 "Sentiment",
}

# Additional lexical diversity measures to probe the Figure 3 claim
# (use only those that actually exist in the data; others are skipped quietly)
LEXDIV_CANDIDATES = {
    "L_TTR":  "Type-token ratio",
    "L_MTLD": "MTLD",
    "L_HDD":  "HD-D",
    "L_MATTR":"MATTR",
    "L_Yule_K": "Yule's K (inv.)",  # informational only
}

EMOTION_FEATURES = {
    "sent_emotion_joy":          "Joy",
    "sent_emotion_sadness":      "Sadness",
    "sent_emotion_anger":        "Anger",
    "sent_emotion_fear":         "Fear",
    "sent_emotion_disgust":      "Disgust",
    "sent_emotion_surprise":     "Surprise",
    "sent_emotion_trust":        "Trust",
    "sent_emotion_anticipation": "Anticipation",
}

POS_FEATURES = {
    "pos_NOUN": "Nouns",
    "pos_VERB": "Verbs",
    "pos_ADJ":  "Adjectives",
    "pos_ADV":  "Adverbs",
    "pos_PRON": "Pronouns",
    "pos_DET":  "Determiners",
    "pos_ADP":  "Adpositions",
}

ALPHA = 0.05

# =====================
# ====== CODE =========
# =====================
import json
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")


# ---------- helpers ----------
def zscore(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    std = s.std(ddof=0)
    if std == 0 or pd.isna(std):
        return pd.Series(np.zeros(len(s)), index=s.index)
    return (s - s.mean()) / std


def find_first_col(df: pd.DataFrame, candidates):
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand and cand.lower() in lower:
            return lower[cand.lower()]
    for cand in candidates:
        if not cand:
            continue
        for c in df.columns:
            if cand.lower() in c.lower():
                return c
    return None


def resolve_col(df: pd.DataFrame, user_key: str, guesses):
    direct = COLS.get(user_key)
    if direct is not None and direct in df.columns:
        return direct
    return find_first_col(df, guesses)


def apply_exclusions(df: pd.DataFrame, rules):
    logs = []
    out = df.copy()
    for rule in rules or []:
        col = rule.get("column")
        vals = rule.get("values", [])
        cis = bool(rule.get("case_insensitive", True))
        mode = (rule.get("match") or "exact").lower()
        if col is None or col not in out.columns or not vals:
            logs.append({"rule": rule, "applied": False, "dropped": 0,
                         "reason": "column/values missing"})
            continue
        before = len(out)
        series = out[col].astype(str)
        if cis:
            series_cmp = series.str.casefold()
            vals_cmp = [str(v).casefold() for v in vals]
        else:
            series_cmp = series
            vals_cmp = [str(v) for v in vals]

        if mode == "exact":
            mask = series_cmp.isin(vals_cmp)
        elif mode == "contains":
            mask = pd.Series(False, index=series_cmp.index)
            for v in vals_cmp:
                mask = mask | series_cmp.str.contains(v, na=False)
        else:
            mask = series_cmp.isin(vals_cmp)

        out = out.loc[~mask].copy()
        logs.append({"rule": rule, "applied": True, "dropped": before - len(out)})
    return out, logs


# ---------- Kruskal-Wallis + effect sizes ----------
def kruskal_wallis_with_effects(groups):
    """
    groups: list of 1-D numpy arrays (one per party), NaNs already removed.
    Returns dict with H, df, p, n, epsilon_squared, eta2_H, per-group n.
    """
    groups = [np.asarray(g, dtype=float) for g in groups]
    groups = [g for g in groups if g.size > 0]
    k = len(groups)
    n = int(sum(g.size for g in groups))
    if k < 2 or n < (k + 1):
        return None

    H, p = stats.kruskal(*groups, nan_policy="omit")
    df = k - 1
    # Effect sizes (Tomczak & Tomczak 2014)
    # epsilon-squared: ranges 0..1, bias-corrected
    # eta-squared_H:   H / (n - 1), also used in the literature
    eps2 = (H - k + 1) / (n - k) if (n - k) > 0 else np.nan
    # clip tiny negatives to 0 (can occur when H < k-1, i.e. nominally null)
    if np.isfinite(eps2) and eps2 < 0:
        eps2 = 0.0
    eta2H = H / (n - 1) if n > 1 else np.nan
    return {
        "H": float(H),
        "df": int(df),
        "p": float(p),
        "n": n,
        "epsilon_squared": float(eps2) if np.isfinite(eps2) else np.nan,
        "eta2_H": float(eta2H) if np.isfinite(eta2H) else np.nan,
        "per_group_n": [int(g.size) for g in groups],
    }


# ---------- Dunn's post-hoc (with Holm adjustment) ----------
def dunn_posthoc(df: pd.DataFrame, value_col: str, group_col: str,
                 group_order=None, p_adjust: str = "holm"):
    """
    Dunn's (1964) post-hoc test using averaged ranks on the pooled sample,
    with tie correction (Siegel & Castellan 1988).

    Returns a DataFrame with one row per unordered pair, columns:
        group_a, group_b, n_a, n_b, mean_rank_a, mean_rank_b,
        z, p_raw, p_adj (Holm by default).
    """
    sub = df[[value_col, group_col]].dropna().copy()
    sub[group_col] = sub[group_col].astype(str)
    if group_order is None:
        levels = sorted(sub[group_col].unique().tolist())
    else:
        levels = [g for g in group_order if g in sub[group_col].unique()]
    if len(levels) < 2:
        return pd.DataFrame()

    # Pooled ranks (average method for ties)
    vals = sub[value_col].to_numpy(dtype=float)
    ranks = stats.rankdata(vals, method="average")
    sub["_rank"] = ranks

    # Tie correction factor: T = sum(t^3 - t) across tied groups
    # Use unique-counts to compute t for ties.
    _, counts = np.unique(vals, return_counts=True)
    ties = counts[counts > 1]
    T = float(np.sum(ties ** 3 - ties)) if ties.size > 0 else 0.0

    N = len(sub)
    sigma2 = (N * (N + 1) / 12.0) - (T / (12.0 * (N - 1))) if N > 1 else np.nan

    per_group = {g: sub.loc[sub[group_col] == g, "_rank"].to_numpy() for g in levels}

    rows = []
    for a, b in combinations(levels, 2):
        ra, rb = per_group[a], per_group[b]
        na, nb = ra.size, rb.size
        if na == 0 or nb == 0:
            continue
        mean_a, mean_b = float(ra.mean()), float(rb.mean())
        se = np.sqrt(sigma2 * (1.0 / na + 1.0 / nb)) if np.isfinite(sigma2) else np.nan
        if not np.isfinite(se) or se == 0:
            z = np.nan
            p_raw = np.nan
        else:
            z = (mean_a - mean_b) / se
            p_raw = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
        rows.append({
            "group_a": a, "group_b": b,
            "n_a": int(na), "n_b": int(nb),
            "mean_rank_a": mean_a, "mean_rank_b": mean_b,
            "z": float(z) if np.isfinite(z) else np.nan,
            "p_raw": float(p_raw) if np.isfinite(p_raw) else np.nan,
        })

    out = pd.DataFrame(rows)
    if out.empty:
        return out

    pvals = out["p_raw"].to_numpy()
    finite_mask = np.isfinite(pvals)
    adj = np.full_like(pvals, np.nan, dtype=float)
    if finite_mask.any():
        reject, padj, _, _ = multipletests(pvals[finite_mask], method=p_adjust)
        adj[finite_mask] = padj
    out["p_adj"] = adj
    out["p_adjust_method"] = p_adjust
    return out


# ---------- feature family processing ----------
def test_family(df: pd.DataFrame, party_col: str, family_name: str,
                features: dict, available_cols: set):
    """
    Runs KW omnibus for every feature in `features` that is actually present
    in the data, plus Holm adjustment within the family.
    Returns (omnibus_rows, dunn_rows).
    """
    omnibus_rows = []
    dunn_rows = []

    # Filter to features present in the data
    feats = [(c, lbl) for c, lbl in features.items() if c in available_cols]
    if not feats:
        return omnibus_rows, dunn_rows

    # Build per-party arrays in canonical party order
    parties = [p for p in PARTY_ORDER if p in df[party_col].unique()]

    # 1) omnibus per feature
    raw_ps = []
    feature_meta = []
    for col, lbl in feats:
        series = pd.to_numeric(df[col], errors="coerce")
        groups = [series[df[party_col] == p].dropna().to_numpy() for p in parties]
        res = kruskal_wallis_with_effects(groups)
        if res is None:
            continue
        raw_ps.append(res["p"])
        feature_meta.append((col, lbl, res, parties))

    if not feature_meta:
        return omnibus_rows, dunn_rows

    # Holm within family
    reject, padj, _, _ = multipletests(raw_ps, method="holm")
    for (col, lbl, res, parties), p_hb, rej in zip(feature_meta, padj, reject):
        omnibus_rows.append({
            "family": family_name,
            "feature_column": col,
            "feature_label": lbl,
            "n": res["n"],
            **{f"n_{p}": nn for p, nn in zip(parties, res["per_group_n"])},
            "k_groups": len(parties),
            "H": res["H"],
            "df": res["df"],
            "p_raw": res["p"],
            "p_holm_family": float(p_hb),
            "epsilon_squared": res["epsilon_squared"],
            "eta2_H": res["eta2_H"],
            "significant_family_Holm": bool(rej),
        })

        # 2) Dunn post-hoc only if omnibus is family-adjusted significant
        if rej:
            dunn = dunn_posthoc(df[[col, party_col]].rename(
                columns={col: "_y", party_col: "_g"}),
                value_col="_y", group_col="_g",
                group_order=parties, p_adjust="holm")
            if not dunn.empty:
                dunn.insert(0, "feature_label", lbl)
                dunn.insert(0, "feature_column", col)
                dunn.insert(0, "family", family_name)
                dunn_rows.append(dunn)

    return omnibus_rows, dunn_rows


# ---------- Word output ----------
def write_docx(omnibus_df: pd.DataFrame, dunn_df: pd.DataFrame,
               n_per_party: dict, total_n: int, out_path: Path):
    """
    Produce `Appendix_A_Statistical_testing_results.docx` ready to be pasted
    into the manuscript. Tables are numbered (and cross-referenced from the
    main text) as:
        A1 - Stylistic features     (Kruskal-Wallis)
        A2 - Emotion dimensions     (Kruskal-Wallis)
        A3 - Part-of-speech         (Kruskal-Wallis)
        A4 - Lexical diversity      (Kruskal-Wallis)
        A5 - Dunn's post-hoc pairwise contrasts (Holm-adjusted)
    """
    from docx import Document
    from docx.shared import Pt

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    doc.add_heading("Appendix A. Statistical testing results", level=1)

    def _fmt_p(x):
        if not np.isfinite(x):
            return "\u2014"
        if x < 0.001:
            return "<.001"
        return f"{x:.3f}".lstrip("0")

    def _fmt_eff(x):
        if not np.isfinite(x):
            return "\u2014"
        return f"{x:.3f}".lstrip("0")

    def _add_family_table(df_fam: pd.DataFrame, caption: str):
        doc.add_paragraph()  # spacer
        cap = doc.add_paragraph()
        cap_run = cap.add_run(caption)
        cap_run.bold = True

        if df_fam.empty:
            doc.add_paragraph("(No features in this family were present in the data.)")
            return

        headers = ["Feature", "H", "df", "p (raw)", "p (Holm, family)",
                   "\u03b5\u00b2", "Significant"]
        table = doc.add_table(rows=1, cols=len(headers))
        table.style = "Light Grid Accent 1"
        hdr_cells = table.rows[0].cells
        for i, h_ in enumerate(headers):
            para = hdr_cells[i].paragraphs[0]
            run = para.add_run(h_)
            run.bold = True

        for _, r in df_fam.iterrows():
            row = table.add_row().cells
            row[0].text = str(r["feature_label"])
            row[1].text = f"{r['H']:.2f}"
            row[2].text = f"{int(r['df'])}"
            row[3].text = _fmt_p(r["p_raw"])
            row[4].text = _fmt_p(r["p_holm_family"])
            row[5].text = _fmt_eff(r["epsilon_squared"])
            row[6].text = "Yes" if r["significant_family_Holm"] else "No"

    # Split by family, preserve canonical ordering.
    # Tables A1..A4 are the four Kruskal-Wallis families (stylistic, emotion,
    # morphological POS, lexical diversity); A5 is the Dunn post-hoc summary.
    fam_order = ["stylistic", "emotion", "morphological_POS", "lexical_diversity"]
    fam_captions = {
        "stylistic":  "Table A1. Kruskal\u2013Wallis omnibus tests for stylistic features (Figure 5).",
        "emotion":    "Table A2. Kruskal\u2013Wallis omnibus tests for emotion dimensions (Figure 6).",
        "morphological_POS": "Table A3. Kruskal\u2013Wallis omnibus tests for part-of-speech usage (Morphological analysis).",
        "lexical_diversity": "Table A4. Kruskal\u2013Wallis omnibus tests for lexical diversity indices (Figure 3).",
    }
    for fam in fam_order:
        df_fam = omnibus_df[omnibus_df["family"] == fam].copy()
        _add_family_table(df_fam, fam_captions[fam])

    # Any unexpected extra families should still appear, but after A1-A4.
    extras = [f for f in omnibus_df["family"].unique() if f not in fam_order]
    for fam in extras:
        df_fam = omnibus_df[omnibus_df["family"] == fam].copy()
        _add_family_table(df_fam, f"Table A\u2014. Kruskal\u2013Wallis tests ({fam}).")

    # Pairwise post-hoc summary (A5)
    doc.add_paragraph()
    cap = doc.add_paragraph()
    cap_run = cap.add_run(
        "Table A5. Dunn\u2019s post-hoc pairwise contrasts (Holm-adjusted), "
        "features with significant omnibus only."
    )
    cap_run.bold = True

    if dunn_df.empty:
        doc.add_paragraph("(No feature reached family-adjusted omnibus significance.)")
    else:
        headers = ["Feature", "Pair", "z", "p (raw)", "p (Holm)", "Sig."]
        table = doc.add_table(rows=1, cols=len(headers))
        table.style = "Light Grid Accent 1"
        for i, h_ in enumerate(headers):
            para = table.rows[0].cells[i].paragraphs[0]
            run = para.add_run(h_)
            run.bold = True
        for _, r in dunn_df.iterrows():
            row = table.add_row().cells
            row[0].text = str(r["feature_label"])
            row[1].text = f"{r['group_a']} vs {r['group_b']}"
            row[2].text = f"{r['z']:.2f}" if np.isfinite(r["z"]) else "\u2014"
            row[3].text = _fmt_p(r["p_raw"])
            row[4].text = _fmt_p(r["p_adj"])
            row[5].text = "*" if (np.isfinite(r["p_adj"]) and r["p_adj"] < ALPHA) else ""

    # Closing note for the appendix
    doc.add_paragraph()
    note = doc.add_paragraph()
    note.add_run(
        "Note. Tests run on the same analytic sample as the party-level figures "
        "(n = {n}; ND = {nd}, PASOK = {pa}, EDHK = {ed}, KKE = {kke}, "
        "KKE Interior = {kki}; BERTopic outliers excluded, parties with "
        "n < 50 omitted). Raw feature scales are used; z-scores shown in the "
        "figures are monotone transformations and therefore yield identical "
        "ranks and identical Kruskal\u2013Wallis results. Family-wise Holm"
        "\u2013Bonferroni correction was applied within each feature family "
        "(stylistic, emotion, morphological, lexical diversity); Dunn\u2019s "
        "post-hoc contrasts in Table A5 use within-feature Holm adjustment "
        "and are reported only for features whose family-adjusted omnibus "
        "reached p < .05.".format(
            n=total_n,
            nd=n_per_party.get("ND", 0),
            pa=n_per_party.get("PASOK", 0),
            ed=n_per_party.get("EDHK", 0),
            kke=n_per_party.get("KKE", 0),
            kki=n_per_party.get("KKE Interior", 0),
        )
    ).italic = True

    out_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_path))


# ---------- main ----------
def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)
    if not DATA_XLSX.exists():
        raise FileNotFoundError(f"Cannot find {DATA_XLSX}")

    # Load
    xls = pd.ExcelFile(DATA_XLSX)
    if SHEET_NAME is None:
        SHEET = None
        for name in ["docs", "sheet1", "data", "Dataset", "dataset", "Sheet1"]:
            if name in xls.sheet_names:
                SHEET = name
                break
        if SHEET is None:
            SHEET = xls.sheet_names[0]
    else:
        SHEET = SHEET_NAME
    df = pd.read_excel(DATA_XLSX, sheet_name=SHEET)

    # Resolve core columns
    party_col = resolve_col(df, "party", ["party", "party_name", "Party"])
    topic_col = resolve_col(df, "topic", ["topic", "topic_label", "BERTopic"])
    if party_col is None:
        raise RuntimeError("Party column not found.")

    manifest = {
        "source": {
            "data_xlsx": str(DATA_XLSX),
            "sheet": SHEET,
            "party_col": party_col,
            "topic_col": topic_col,
        },
        "filters_applied": [],
        "analytic_sample": {},
        "features_tested": {},
    }

    # Apply exclusions and rename parties -- exactly as in the EMM script
    df, filt_logs = apply_exclusions(df, EXCLUDE_ROWS)
    manifest["filters_applied"] = filt_logs
    df[party_col] = df[party_col].replace(PARTY_RENAME)

    # Keep only the 5 main parties (order defined by PARTY_ORDER)
    df = df[df[party_col].isin(PARTY_ORDER)].copy()

    # Build composite_complexity_index if it is missing (matches EMM script)
    if "composite_complexity_index" not in df.columns:
        asl = find_first_col(df, ["avg_sentence_length", "AvgSentenceLength"])
        awl = find_first_col(df, ["avg_word_length", "AvgWordLength"])
        sub = find_first_col(df, ["subordinate_clauses_per_sentence",
                                  "clause_complexity_index"])
        comps = [zscore(df[c]) for c in [asl, awl, sub]
                 if c is not None and c in df.columns]
        if comps:
            df["composite_complexity_index"] = pd.concat(comps, axis=1).mean(axis=1)
            manifest["notes_composite_complexity"] = (
                "Constructed from z-scored avg_sentence_length, avg_word_length, "
                "subordinate_clauses_per_sentence (same logic as EMM script)."
            )

    total_n = len(df)
    per_party_n = df[party_col].value_counts().reindex(PARTY_ORDER, fill_value=0).to_dict()
    manifest["analytic_sample"] = {"n_total": int(total_n),
                                   "per_party": {k: int(v) for k, v in per_party_n.items()}}

    available_cols = set(df.columns)

    # --- run tests per family ---
    omni_rows, dunn_pieces = [], []
    for fam_name, fam_spec in [
        ("stylistic",           STYLISTIC_FEATURES),
        ("emotion",             EMOTION_FEATURES),
        ("morphological_POS",   POS_FEATURES),
        ("lexical_diversity",   LEXDIV_CANDIDATES),
    ]:
        manifest["features_tested"][fam_name] = [c for c in fam_spec if c in available_cols]
        o, d = test_family(df, party_col, fam_name, fam_spec, available_cols)
        omni_rows.extend(o)
        dunn_pieces.extend(d)

    omnibus_df = pd.DataFrame(omni_rows)
    dunn_df = pd.concat(dunn_pieces, ignore_index=True) if dunn_pieces else pd.DataFrame()

    # --- write outputs ---
    OUTDIR.mkdir(parents=True, exist_ok=True)
    omnibus_csv = OUTDIR / "kw_omnibus_by_feature.csv"
    dunn_csv    = OUTDIR / "dunn_posthoc_all_pairs.csv"
    manifest_js = OUTDIR / "kw_manifest.json"
    docx_out    = OUTDIR / "Appendix_A_Statistical_testing_results.docx"

    omnibus_df.to_csv(omnibus_csv, index=False)
    dunn_df.to_csv(dunn_csv, index=False)
    manifest_js.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                           encoding="utf-8")
    write_docx(omnibus_df, dunn_df, per_party_n, total_n, docx_out)

    # --- console summary ---
    print("\n==============================================================")
    print("Kruskal-Wallis omnibus tests by family (Holm within family)")
    print("==============================================================")
    print(f"Analytic sample: n = {total_n}")
    for p, n in per_party_n.items():
        print(f"  {p:<14} n = {n}")
    print()
    if omnibus_df.empty:
        print("No features could be tested.")
    else:
        show = omnibus_df[["family", "feature_label", "H", "df",
                           "p_raw", "p_holm_family", "epsilon_squared",
                           "significant_family_Holm"]].copy()
        show["H"] = show["H"].round(2)
        show["p_raw"] = show["p_raw"].apply(lambda v: f"{v:.4g}")
        show["p_holm_family"] = show["p_holm_family"].apply(lambda v: f"{v:.4g}")
        show["epsilon_squared"] = show["epsilon_squared"].round(3)
        print(show.to_string(index=False))

    print("\nOutputs written to:")
    print(f"  {omnibus_csv}")
    print(f"  {dunn_csv}")
    print(f"  {manifest_js}")
    print(f"  {docx_out}")


if __name__ == "__main__":
    main()
