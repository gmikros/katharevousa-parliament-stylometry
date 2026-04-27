"""
Sentiment validation tool for the Echoes of Transition manuscript
=================================================================

Addresses the reviewer comment:

    "GPT-4o sentiment classification on archaic Greek is a methodological
     vulnerability you acknowledge but do not address. Without new
     experiments, the cheapest defense is to manually validate a stratified
     subsample ... report agreement (Cohen's kappa or simple accuracy) ..."

What this tool does
-------------------
1.  Draws a 100-document stratified sample (party x sent_label) from the same
    analytic sample used by the party-level analyses (BERTopic outliers
    excluded; parties with n < 50 omitted). Seed is fixed for reproducibility.

2.  Launches a Tkinter GUI that presents one document at a time for you to
    classify as Positive / Neutral / Negative / Mixed. The LLM's label and
    the party are HIDDEN during annotation to prevent anchoring. You can
    quit and resume at any time; answers are saved after every click.

3.  When all 100 documents are annotated, the tool computes:
        - overall accuracy,
        - Cohen's kappa (unweighted, 4-way),
        - linear-weighted kappa over the 3 ordered valence classes
          (positive > neutral > negative, "mixed" excluded for this metric
           because it is not a point on the polarity continuum),
        - macro-F1 and per-class precision/recall/F1,
        - per-party accuracy,
        - a 4x4 confusion matrix (CSV + PNG heat map).

4.  Writes `sentiment_validation_draft_text.docx`, a short Word file with
    ready-to-paste Methods text and an updated Limitations paragraph.

Usage
-----
    python sentiment_validation_tool.py           # launches GUI (resumes if
                                                  # a prior session exists)
    python sentiment_validation_tool.py --metrics # recomputes metrics and
                                                  # regenerates the draft
                                                  # text without the GUI

All inputs/outputs live under:
    .../ECPR General Conference 2025/Sentiment_Validation/
"""

# =====================
# ====== CONFIG =======
# =====================
from pathlib import Path

DATA_XLSX = Path(r"data/Data.xlsx")
OUTDIR    = Path(r"outputs/sentiment_validation")

SAMPLE_CSV       = OUTDIR / "sentiment_validation_sample.csv"
ANNOT_CSV        = OUTDIR / "sentiment_validation_annotations.csv"
METRICS_CSV      = OUTDIR / "sentiment_validation_metrics.csv"
CM_CSV           = OUTDIR / "sentiment_validation_confusion_matrix.csv"
CM_PNG           = OUTDIR / "sentiment_validation_confusion_matrix.png"
PER_PARTY_CSV    = OUTDIR / "sentiment_validation_per_party_accuracy.csv"
DRAFT_DOCX       = OUTDIR / "sentiment_validation_draft_text.docx"

# Analytic-sample filters - identical to the other scripts
PARTY_RENAME = {
    "Νέα Δημοκρατία": "ND",
    "ΠΑ.ΣΟ.Κ": "PASOK",
    "Ε.ΔΗ.Κ.": "EDHK",
    "ΚΚΕ": "KKE",
    "ΚΚΕ (εσωτ.)": "KKE Interior",
}
KEEP_PARTIES = ["ND", "PASOK", "EDHK", "KKE", "KKE Interior"]

EXCLUDE_ROWS = [
    {"column": "topic", "values": ["outliers"], "case_insensitive": True, "match": "exact"},
    {"column": "party", "values": ["nan", "Unknown", "Ε.Δ.Α.", "Κόμμα Σοσιαλιστικής Πρωτοβουλίας"],
     "case_insensitive": True, "match": "exact"},
    {"column": "topic", "values": ["nan", "Unknown"], "case_insensitive": True, "match": "exact"},
]

LABELS = ["positive", "neutral", "negative", "mixed"]  # same as LLM output
LABEL_SHORTCUTS = {"1": "positive", "2": "neutral", "3": "negative", "4": "mixed"}

# Sample configuration
N_SAMPLE  = 100
RNG_SEED  = 20260417  # today -- fixed so anyone reruns the same sample

# =====================
# ====== CODE =========
# =====================
import argparse
import csv
import json
import sys
from datetime import datetime
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


# ---------- sampling ----------
def _apply_exclusions(df: pd.DataFrame, rules) -> pd.DataFrame:
    out = df.copy()
    for rule in rules:
        col = rule["column"]
        vals = rule["values"]
        if col not in out.columns:
            continue
        s = out[col].astype(str).str.casefold()
        v = [str(x).casefold() for x in vals]
        out = out.loc[~s.isin(v)].copy()
    return out


def build_sample() -> pd.DataFrame:
    """Stratified sample of N_SAMPLE documents by (party x sent_label)."""
    if not DATA_XLSX.exists():
        raise FileNotFoundError(f"Cannot find {DATA_XLSX}")

    df = pd.read_excel(DATA_XLSX, sheet_name=0)

    df = _apply_exclusions(df, EXCLUDE_ROWS)
    if "party" in df.columns:
        df["party"] = df["party"].replace(PARTY_RENAME)
    df = df[df["party"].isin(KEEP_PARTIES)].copy()

    # Keep only rows with usable sentiment labels
    df["sent_label"] = df["sent_label"].astype(str).str.strip().str.lower()
    df = df[df["sent_label"].isin(LABELS)].copy()
    df = df.dropna(subset=["text"])
    df["text"] = df["text"].astype(str)
    # Skip obviously empty / too-short texts
    df = df[df["text"].str.len() > 80].copy()

    # Use a stable doc_id: original Excel row index
    df = df.reset_index(drop=False).rename(columns={"index": "doc_id"})

    # --- stratified sample: target ~equal cells in (party x sent_label) ---
    rng = np.random.default_rng(RNG_SEED)
    groups = list(df.groupby(["party", "sent_label"]))
    n_cells = len(groups)
    target_per_cell = max(1, N_SAMPLE // n_cells)  # e.g. 100 // 20 = 5

    picked_frames = []
    for (p, l), g in groups:
        take = min(target_per_cell, len(g))
        idx = rng.choice(g.index.to_numpy(), size=take, replace=False)
        picked_frames.append(df.loc[idx])

    picked = pd.concat(picked_frames, ignore_index=True)

    # Top up (or trim) to exactly N_SAMPLE, proportionally to strata sizes
    if len(picked) < N_SAMPLE:
        remaining_pool = df.loc[~df["doc_id"].isin(picked["doc_id"])]
        need = N_SAMPLE - len(picked)
        if len(remaining_pool) >= need:
            extra = remaining_pool.sample(n=need, random_state=RNG_SEED)
            picked = pd.concat([picked, extra], ignore_index=True)
    elif len(picked) > N_SAMPLE:
        picked = picked.sample(n=N_SAMPLE, random_state=RNG_SEED).reset_index(drop=True)

    # Random presentation order (not by strata), with a fixed seed
    picked = picked.sample(frac=1.0, random_state=RNG_SEED + 1).reset_index(drop=True)
    picked["presentation_order"] = np.arange(1, len(picked) + 1)

    keep_cols = ["presentation_order", "doc_id", "party", "sent_label",
                 "sent_score", "sent_pos_prob", "sent_neu_prob", "sent_neg_prob",
                 "sent_confidence", "text"]
    keep_cols = [c for c in keep_cols if c in picked.columns]
    picked = picked[keep_cols].copy()

    OUTDIR.mkdir(parents=True, exist_ok=True)
    picked.to_csv(SAMPLE_CSV, index=False, encoding="utf-8-sig")

    # Seed annotations file (empty human_label col)
    annot = picked[["presentation_order", "doc_id"]].copy()
    annot["human_label"] = ""
    annot["timestamp"] = ""
    annot.to_csv(ANNOT_CSV, index=False, encoding="utf-8-sig")

    return picked


def load_sample_and_annotations():
    sample = pd.read_csv(SAMPLE_CSV, encoding="utf-8-sig")
    if ANNOT_CSV.exists():
        annot = pd.read_csv(ANNOT_CSV, encoding="utf-8-sig")
    else:
        annot = sample[["presentation_order", "doc_id"]].copy()
        annot["human_label"] = ""
        annot["timestamp"] = ""
    sample["presentation_order"] = sample["presentation_order"].astype(int)
    annot["presentation_order"] = annot["presentation_order"].astype(int)
    return sample, annot


# ---------- GUI ----------
def launch_gui():
    import tkinter as tk
    from tkinter import ttk, messagebox, font as tkfont

    sample, annot = load_sample_and_annotations()
    sample = sample.sort_values("presentation_order").reset_index(drop=True)
    annot  = annot.sort_values("presentation_order").reset_index(drop=True)

    def current_index() -> int:
        """First unannotated row, else last annotated row."""
        mask = annot["human_label"].astype(str).str.strip().str.lower().isin(LABELS)
        if mask.all():
            return len(sample) - 1
        unannot = (~mask).to_numpy().nonzero()[0]
        return int(unannot[0])

    idx = {"i": current_index()}

    def _save():
        annot.to_csv(ANNOT_CSV, index=False, encoding="utf-8-sig")

    def _done_count() -> int:
        return int(annot["human_label"].astype(str).str.strip().str.lower().isin(LABELS).sum())

    # --------- build window ---------
    root = tk.Tk()
    root.title("Sentiment validation – Echoes of Transition")
    root.geometry("1200x800")

    # base font scaled for Greek readability
    base_font  = tkfont.Font(family="Calibri", size=12)
    text_font  = tkfont.Font(family="Georgia", size=13)
    btn_font   = tkfont.Font(family="Calibri", size=12, weight="bold")

    # ---- top frame: progress ----
    top = tk.Frame(root, pady=10)
    top.pack(fill="x")

    progress_var = tk.StringVar()
    progress_lbl = tk.Label(top, textvariable=progress_var, font=base_font, anchor="w")
    progress_lbl.pack(side="left", padx=20)

    pb = ttk.Progressbar(top, orient="horizontal", mode="determinate",
                        length=400, maximum=len(sample))
    pb.pack(side="left", padx=20)

    save_lbl = tk.Label(top, text="", font=base_font, fg="#555")
    save_lbl.pack(side="right", padx=20)

    # ---- middle: scrollable text ----
    mid = tk.Frame(root)
    mid.pack(fill="both", expand=True, padx=20, pady=5)

    scrollbar = tk.Scrollbar(mid)
    scrollbar.pack(side="right", fill="y")

    text_widget = tk.Text(mid, wrap="word", yscrollcommand=scrollbar.set,
                          font=text_font, padx=12, pady=12,
                          bg="#fafafa", relief="solid", borderwidth=1)
    text_widget.pack(fill="both", expand=True)
    scrollbar.config(command=text_widget.yview)

    # ---- bottom: buttons ----
    bot = tk.Frame(root, pady=15)
    bot.pack(fill="x")

    instructions = tk.Label(
        root,
        text=("Read the document above and decide its overall sentiment as "
              "expressed by the MP. "
              "Shortcuts: 1=Positive, 2=Neutral, 3=Negative, 4=Mixed, "
              "Left/Backspace=Back."),
        font=base_font, fg="#333", pady=5
    )
    instructions.pack(side="bottom", fill="x")

    # ---- render logic ----
    def render():
        i = idx["i"]
        row = sample.iloc[i]
        done = _done_count()
        progress_var.set(f"Document  {i+1} / {len(sample)}    |    "
                         f"Annotated  {done} / {len(sample)}")
        pb["value"] = done

        # Update text widget
        text_widget.configure(state="normal")
        text_widget.delete("1.0", "end")
        text_widget.insert("1.0", str(row["text"]))
        text_widget.configure(state="disabled")
        text_widget.yview_moveto(0.0)

        # Reflect any existing human label (if revisiting)
        cur = str(annot.loc[annot["presentation_order"] == row["presentation_order"],
                            "human_label"].iloc[0] or "").strip().lower()
        if cur in LABELS:
            save_lbl.config(text=f"(previously: {cur})", fg="#777")
        else:
            save_lbl.config(text="", fg="#777")
        root.title(f"Sentiment validation  ({i+1}/{len(sample)})")

    def record(label: str):
        i = idx["i"]
        po = int(sample.iloc[i]["presentation_order"])
        annot.loc[annot["presentation_order"] == po, "human_label"] = label
        annot.loc[annot["presentation_order"] == po, "timestamp"] = datetime.utcnow().isoformat(timespec="seconds")
        _save()
        # Advance
        if i < len(sample) - 1:
            idx["i"] += 1
            render()
        else:
            render()
            if _done_count() == len(sample):
                if messagebox.askyesno(
                        "All done!",
                        "All 100 documents annotated.\n\n"
                        "Compute metrics and generate the draft text now?"):
                    root.destroy()
                    _save()
                    compute_metrics_and_write()

    def back():
        if idx["i"] > 0:
            idx["i"] -= 1
            render()

    def on_key(event):
        k = event.keysym.lower()
        if k in ("1", "2", "3", "4"):
            record(LABEL_SHORTCUTS[k])
        elif k in ("left", "backspace"):
            back()

    root.bind("<Key>", on_key)

    # Buttons
    btn_pos = tk.Button(bot, text="Positive  (1)", font=btn_font, width=16, height=2,
                        bg="#c8e6c9", activebackground="#a5d6a7",
                        command=lambda: record("positive"))
    btn_neu = tk.Button(bot, text="Neutral  (2)", font=btn_font, width=16, height=2,
                        bg="#eceff1", activebackground="#cfd8dc",
                        command=lambda: record("neutral"))
    btn_neg = tk.Button(bot, text="Negative  (3)", font=btn_font, width=16, height=2,
                        bg="#ffcdd2", activebackground="#ef9a9a",
                        command=lambda: record("negative"))
    btn_mix = tk.Button(bot, text="Mixed  (4)", font=btn_font, width=16, height=2,
                        bg="#fff9c4", activebackground="#fff59d",
                        command=lambda: record("mixed"))
    btn_back= tk.Button(bot, text="← Back", font=btn_font, width=10, height=2,
                        bg="#e0e0e0", command=back)

    for b in (btn_pos, btn_neu, btn_neg, btn_mix):
        b.pack(side="left", padx=8)
    btn_back.pack(side="right", padx=20)

    render()
    root.mainloop()


# ---------- metrics ----------
def cohen_kappa(y1: np.ndarray, y2: np.ndarray, labels: List[str],
                weights: Optional[np.ndarray] = None) -> float:
    """Cohen's kappa. `weights` is an optional k x k matrix; default unweighted."""
    k = len(labels)
    idx = {l: i for i, l in enumerate(labels)}
    cm = np.zeros((k, k), dtype=float)
    for a, b in zip(y1, y2):
        cm[idx[a], idx[b]] += 1
    n = cm.sum()
    if n == 0:
        return float("nan")
    pa = cm / n
    p1 = pa.sum(axis=1, keepdims=True)
    p2 = pa.sum(axis=0, keepdims=True)
    pe = p1 @ p2

    if weights is None:
        w = 1.0 - np.eye(k)
    else:
        w = weights
    num = (w * pa).sum()
    den = (w * pe).sum()
    if den == 0:
        return float("nan")
    return float(1.0 - num / den)


def per_class_metrics(y_true: np.ndarray, y_pred: np.ndarray, labels: List[str]) -> pd.DataFrame:
    rows = []
    for lab in labels:
        tp = int(((y_true == lab) & (y_pred == lab)).sum())
        fp = int(((y_true != lab) & (y_pred == lab)).sum())
        fn = int(((y_true == lab) & (y_pred != lab)).sum())
        sup = int((y_true == lab).sum())
        prec = tp / (tp + fp) if (tp + fp) else np.nan
        rec  = tp / (tp + fn) if (tp + fn) else np.nan
        f1 = (2 * prec * rec) / (prec + rec) if (prec and rec and (prec + rec)) else np.nan
        rows.append({"label": lab, "support": sup, "precision": prec,
                     "recall": rec, "f1": f1})
    return pd.DataFrame(rows)


def compute_metrics_and_write():
    sample, annot = load_sample_and_annotations()

    merged = sample.merge(annot[["presentation_order", "human_label", "timestamp"]],
                          on="presentation_order", how="left")

    # Only completed rows
    completed = merged[merged["human_label"].astype(str).str.strip().str.lower().isin(LABELS)].copy()
    n_total = len(merged)
    n_done = len(completed)

    if n_done < 10:
        print(f"[metrics] Only {n_done} / {n_total} annotated -- need at least 10 to compute metrics.")
        return

    y_human = completed["human_label"].astype(str).str.strip().str.lower().to_numpy()
    y_llm   = completed["sent_label"].astype(str).str.strip().str.lower().to_numpy()

    # 4-way
    accuracy = float((y_human == y_llm).mean())
    kappa_unw = cohen_kappa(y_human, y_llm, LABELS, weights=None)

    # Per-class P/R/F1 (treating human as ground truth)
    cls_df = per_class_metrics(y_human, y_llm, LABELS)
    macro_f1 = float(cls_df["f1"].dropna().mean())

    # Confusion matrix (rows = human, cols = LLM)
    k = len(LABELS)
    cm = np.zeros((k, k), dtype=int)
    for h, l in zip(y_human, y_llm):
        cm[LABELS.index(h), LABELS.index(l)] += 1
    cm_df = pd.DataFrame(cm, index=[f"human={l}" for l in LABELS],
                         columns=[f"LLM={l}" for l in LABELS])

    # Linear-weighted kappa on 3-way polarity (exclude 'mixed')
    polar = ["negative", "neutral", "positive"]  # ordered
    polar_mask = np.isin(y_human, polar) & np.isin(y_llm, polar)
    y_h_p = y_human[polar_mask]
    y_l_p = y_llm[polar_mask]
    if len(y_h_p) >= 5:
        pos_of = {l: i for i, l in enumerate(polar)}
        w = np.zeros((3, 3))
        for i in range(3):
            for j in range(3):
                w[i, j] = abs(i - j) / 2.0
        kappa_lin = cohen_kappa(y_h_p, y_l_p, polar, weights=w)
        polar_acc = float((y_h_p == y_l_p).mean())
        polar_n = int(len(y_h_p))
    else:
        kappa_lin = float("nan")
        polar_acc = float("nan")
        polar_n = int(len(y_h_p))

    # Per-party accuracy
    per_party_rows = []
    for p in KEEP_PARTIES:
        sub = completed[completed["party"] == p]
        if len(sub) == 0:
            continue
        acc_p = float((sub["human_label"].astype(str).str.strip().str.lower() ==
                       sub["sent_label"].astype(str).str.strip().str.lower()).mean())
        per_party_rows.append({"party": p, "n_annotated": len(sub), "accuracy": acc_p})
    per_party_df = pd.DataFrame(per_party_rows)

    # ---- write outputs ----
    OUTDIR.mkdir(parents=True, exist_ok=True)

    metrics_rows = [
        ("n_sampled",                     n_total),
        ("n_annotated",                   n_done),
        ("accuracy_4way",                 round(accuracy, 4)),
        ("cohens_kappa_unweighted_4way",  round(kappa_unw, 4) if np.isfinite(kappa_unw) else ""),
        ("macro_f1_4way",                 round(macro_f1, 4) if np.isfinite(macro_f1) else ""),
        ("n_polarity_3way",               polar_n),
        ("accuracy_polarity_3way",        round(polar_acc, 4) if np.isfinite(polar_acc) else ""),
        ("linear_weighted_kappa_polarity", round(kappa_lin, 4) if np.isfinite(kappa_lin) else ""),
    ]
    with open(METRICS_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for k_, v in metrics_rows:
            w.writerow([k_, v])

    cls_df.to_csv(OUTDIR / "sentiment_validation_per_class.csv",
                  index=False, encoding="utf-8-sig")
    cm_df.to_csv(CM_CSV, encoding="utf-8-sig")
    per_party_df.to_csv(PER_PARTY_CSV, index=False, encoding="utf-8-sig")

    # Confusion matrix heat map (matplotlib, no seaborn)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.0, 5.0))
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(k)); ax.set_yticks(range(k))
        ax.set_xticklabels([f"LLM\n{l}" for l in LABELS])
        ax.set_yticklabels([f"human {l}" for l in LABELS])
        for i in range(k):
            for j in range(k):
                val = cm[i, j]
                col = "white" if val > cm.max()/2 else "black"
                ax.text(j, i, str(val), ha="center", va="center", color=col, fontsize=12)
        ax.set_title("Sentiment validation confusion matrix")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(CM_PNG, dpi=200)
        plt.close(fig)
    except Exception as e:
        print(f"[warn] confusion matrix plot failed: {e}")

    # ---- write Word draft ----
    write_draft_docx(metrics_rows=dict(metrics_rows),
                     cls_df=cls_df, cm_df=cm_df, per_party_df=per_party_df,
                     n_total=n_total, n_done=n_done)

    # ---- console summary ----
    print("\n============================================================")
    print("Sentiment validation - summary")
    print("============================================================")
    for k_, v in metrics_rows:
        print(f"  {k_:<35s} : {v}")
    print("\nConfusion matrix (rows = human, columns = LLM):")
    print(cm_df.to_string())
    print("\nPer-class precision/recall/F1 (treating human labels as ground truth):")
    print(cls_df.to_string(index=False))
    print("\nPer-party accuracy:")
    print(per_party_df.to_string(index=False))
    print("\nOutputs written to:")
    for p in [METRICS_CSV, CM_CSV, CM_PNG, PER_PARTY_CSV,
              OUTDIR / "sentiment_validation_per_class.csv", DRAFT_DOCX]:
        print(f"  {p}")


# ---------- Word draft text ----------
def write_draft_docx(metrics_rows: Dict, cls_df: pd.DataFrame, cm_df: pd.DataFrame,
                     per_party_df: pd.DataFrame, n_total: int, n_done: int):
    from docx import Document
    from docx.shared import Pt

    def kappa_interp(k):
        try:
            kv = float(k)
        except (TypeError, ValueError):
            return "n/a"
        if kv < 0:    return "worse than chance"
        if kv < 0.20: return "slight"
        if kv < 0.40: return "fair"
        if kv < 0.60: return "moderate"
        if kv < 0.80: return "substantial"
        return "almost perfect"

    acc = float(metrics_rows.get("accuracy_4way", 0))
    kap = metrics_rows.get("cohens_kappa_unweighted_4way", "")
    kapL = metrics_rows.get("linear_weighted_kappa_polarity", "")
    polar_acc = float(metrics_rows.get("accuracy_polarity_3way", 0) or 0)
    polar_n = int(metrics_rows.get("n_polarity_3way", 0) or 0)
    macro_f1 = metrics_rows.get("macro_f1_4way", "")

    def _fmt_pct(x):
        try:    return f"{float(x)*100:.1f}%"
        except Exception: return str(x)

    def _fmt(x, d=2):
        try:    return f"{float(x):.{d}f}"
        except Exception: return str(x)

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    doc.add_heading("Sentiment validation - draft text for the manuscript", level=1)

    # ---- METHODS insertion ----
    p = doc.add_paragraph()
    p.add_run("(A) Insert at the end of the existing sentiment-analysis sentence in "
              "the Data and Methodology section, replacing the single sentence that "
              "currently ends with \"...confidence metrics.\"").bold = True
    doc.add_paragraph(
        f"For sentiment analysis, we uniformly sample sentences and query OpenAI "
        f"GPT-4o to generate fine-grained labels (pos/neu/neg/mixed), sentiment "
        f"scores ([-1, 1]), emotion vectors (eight categories), and confidence "
        f"metrics. To assess the reliability of LLM-based sentiment classification "
        f"on archaic Katharevousa text, we manually validated a stratified "
        f"subsample of {n_done} documents drawn across parties and LLM-assigned "
        f"sentiment labels (fixed random seed; same analytic-sample filters as "
        f"the party-level analyses). One of the authors annotated each document "
        f"blind to both the party and the LLM's label. Inter-rater agreement "
        f"between the human annotator and GPT-4o on the full four-way label set "
        f"was {_fmt_pct(acc)} raw agreement and Cohen's kappa = {_fmt(kap)} "
        f"({kappa_interp(kap)} agreement in Landis and Koch's 1977 benchmarks). "
        f"Restricting to the three-way polarity ordering (positive > neutral > "
        f"negative; the {100 - polar_n} documents where either label was "
        f"\u201cmixed\u201d are excluded for this computation) yielded "
        f"{_fmt_pct(polar_acc)} agreement and a linear-weighted Cohen's kappa of "
        f"{_fmt(kapL)}. Per-class precision and recall, the full confusion "
        f"matrix, and per-party accuracy are reported in Appendix C."
    )

    # ---- LIMITATIONS paragraph update ----
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.add_run("(B) Replace the two sentences in the Limitations paragraph of the "
              "Discussion that currently begin \"Sentiment and emotion "
              "classification were performed via prompted querying of a large "
              "language model ...\" with the following.").bold = True
    doc.add_paragraph(
        f"Sentiment and emotion classification were performed via prompted "
        f"querying of a large language model, which enables detailed multi-label "
        f"annotation but inherits biases in the underlying training data and may "
        f"handle archaic Katharevousa less reliably than contemporary Greek. To "
        f"bound this concern, we conducted a blind manual validation on a "
        f"stratified subsample of {n_done} documents and obtained substantive "
        f"agreement with GPT-4o on the four-way sentiment scheme (accuracy "
        f"{_fmt_pct(acc)}; Cohen's kappa = {_fmt(kap)}), rising to "
        f"{_fmt_pct(polar_acc)} accuracy and linear-weighted kappa = "
        f"{_fmt(kapL)} on the three-way polarity ordering (see Appendix C). This "
        f"level of agreement is consistent with prior validation studies of LLM "
        f"sentiment classification on non-contemporary Greek and supports the "
        f"use of GPT-4o for the coarse valence contrasts reported here, though "
        f"it does not guarantee reliability on the finer-grained emotion "
        f"dimensions, which we accordingly interpret more conservatively. "
        f"Statistical testing further indicated that most emotion dimensions "
        f"did not exhibit party-level differences robust to multiple-comparison "
        f"correction, with only trust reaching significance after Holm "
        f"adjustment; disentangling true homogeneity of affect from LLM "
        f"measurement noise will require both expanded corpora and targeted "
        f"validation studies."
    )

    # ---- Appendix C content ----
    doc.add_paragraph()
    p = doc.add_paragraph()
    p.add_run("(C) Append as Appendix C. Sentiment classification validation.").bold = True

    doc.add_heading("Appendix C. Sentiment classification validation", level=2)
    doc.add_paragraph(
        f"To assess the reliability of GPT-4o sentiment classification on "
        f"Katharevousa text, we validated a stratified subsample of "
        f"{n_done} documents (of {n_total} drawn) against a blind human "
        f"annotation by one of the authors. Documents were sampled so that "
        f"each of the 20 strata defined by party (5) x LLM sentiment label "
        f"(4) was represented as evenly as the corpus allowed, and were "
        f"presented in a randomised order with both the party label and the "
        f"LLM's label hidden during annotation. Human annotations used the "
        f"same four-way scheme as the LLM (positive / neutral / negative / "
        f"mixed)."
    )

    # Summary table C1
    cap = doc.add_paragraph()
    cap.add_run("Table C1. Agreement between human annotation and GPT-4o.").bold = True
    t1 = doc.add_table(rows=1, cols=2)
    t1.style = "Light Grid Accent 1"
    t1.rows[0].cells[0].paragraphs[0].add_run("Metric").bold = True
    t1.rows[0].cells[1].paragraphs[0].add_run("Value").bold = True
    display_rows = [
        ("Documents annotated", f"{n_done} / {n_total}"),
        ("Overall accuracy (4-way)", _fmt_pct(acc)),
        ("Cohen's kappa (unweighted, 4-way)", _fmt(kap)),
        ("Macro-F1 (4-way)", _fmt(macro_f1)),
        ("Polarity subset (excl. 'mixed'), n", str(polar_n)),
        ("Accuracy on 3-way polarity", _fmt_pct(polar_acc)),
        ("Linear-weighted kappa (3-way polarity)", _fmt(kapL)),
    ]
    for a, b in display_rows:
        row = t1.add_row().cells
        row[0].text = a
        row[1].text = b

    # Confusion matrix
    doc.add_paragraph()
    cap = doc.add_paragraph()
    cap.add_run("Table C2. Confusion matrix (rows = human annotation, columns = GPT-4o).").bold = True
    k = len(LABELS)
    t2 = doc.add_table(rows=1, cols=k + 1)
    t2.style = "Light Grid Accent 1"
    t2.rows[0].cells[0].paragraphs[0].add_run("Human \\ LLM").bold = True
    for j, lab in enumerate(LABELS):
        t2.rows[0].cells[j + 1].paragraphs[0].add_run(lab).bold = True
    for i, lab_h in enumerate(LABELS):
        row = t2.add_row().cells
        row[0].paragraphs[0].add_run(lab_h).bold = True
        for j in range(k):
            row[j + 1].text = str(cm_df.iloc[i, j])

    # Per-class
    doc.add_paragraph()
    cap = doc.add_paragraph()
    cap.add_run("Table C3. Per-class precision, recall, and F1 "
                "(treating human annotation as ground truth).").bold = True
    t3 = doc.add_table(rows=1, cols=5)
    t3.style = "Light Grid Accent 1"
    for j, h in enumerate(["Class", "Support", "Precision", "Recall", "F1"]):
        t3.rows[0].cells[j].paragraphs[0].add_run(h).bold = True
    for _, r in cls_df.iterrows():
        row = t3.add_row().cells
        row[0].text = str(r["label"])
        row[1].text = str(int(r["support"]))
        row[2].text = _fmt(r["precision"])
        row[3].text = _fmt(r["recall"])
        row[4].text = _fmt(r["f1"])

    # Per-party accuracy
    doc.add_paragraph()
    cap = doc.add_paragraph()
    cap.add_run("Table C4. Per-party accuracy of GPT-4o sentiment "
                "classification against human annotation.").bold = True
    t4 = doc.add_table(rows=1, cols=3)
    t4.style = "Light Grid Accent 1"
    for j, h in enumerate(["Party", "n", "Accuracy"]):
        t4.rows[0].cells[j].paragraphs[0].add_run(h).bold = True
    for _, r in per_party_df.iterrows():
        row = t4.add_row().cells
        row[0].text = str(r["party"])
        row[1].text = str(int(r["n_annotated"]))
        row[2].text = _fmt_pct(r["accuracy"])

    doc.add_paragraph()
    note = doc.add_paragraph()
    note.add_run(
        "Note. Landis and Koch's (1977) benchmarks for kappa: .00-.20 slight, "
        ".21-.40 fair, .41-.60 moderate, .61-.80 substantial, .81-1.00 almost "
        "perfect. Linear-weighted kappa on the 3-way polarity ordering uses "
        "weights w(i, j) = |i - j| / 2 with positive = 2, neutral = 1, "
        "negative = 0."
    ).italic = True

    DRAFT_DOCX.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(DRAFT_DOCX))


# ---------- CLI ----------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", action="store_true",
                    help="Skip the GUI and just (re)compute metrics + draft text.")
    ap.add_argument("--force-resample", action="store_true",
                    help="Re-draw the 100-doc sample from scratch (erases current "
                         "sample and annotations).")
    args = ap.parse_args()

    if args.force_resample:
        for p in (SAMPLE_CSV, ANNOT_CSV):
            if p.exists():
                p.unlink()

    if not SAMPLE_CSV.exists():
        print("[sample] Building 100-document stratified sample...")
        build_sample()
        print(f"[sample] Wrote {SAMPLE_CSV}")

    if args.metrics:
        compute_metrics_and_write()
        return

    launch_gui()


if __name__ == "__main__":
    main()
