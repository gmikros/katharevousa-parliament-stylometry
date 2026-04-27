"""
Compute the corpus-wide morphological-analysis statistics under the
hybrid pipeline (spaCy POS + Stanza grc case/tense/aspect/mood).

These are the numbers that appear in the Morphological Analysis section
of the manuscript:

    POS distribution (nouns 26.5%, determiners 15.6%, adjectives 9.4%, ...)
    Case distribution (Nom 42.1%, Acc 31.5%, Gen 24.8%, Dat 1.6%, Voc rare)
    Tense / aspect (present 63.7%, imperfective 72.3%)

The script also prints them grouped per-party so the user can audit which
descriptive sentences in the manuscript change once the hybrid replaces
the spaCy-only numbers.

Output:
    hybrid_corpus_stats.csv
    hybrid_morph_stats_for_manuscript.txt   plain-text summary suitable
                                            for paste-and-edit into the
                                            Morphological Analysis section.
"""

# =====================
# ====== CONFIG =======
# =====================
from pathlib import Path

HYBRID_CSV = Path(r"outputs/ancient_greek_validation\Data_hybrid_features.csv")
OUTDIR     = HYBRID_CSV.parent
OUT_CSV    = OUTDIR / "hybrid_corpus_stats.csv"
OUT_TXT    = OUTDIR / "hybrid_morph_stats_for_manuscript.txt"

PARTY_RENAME = {
    "Νέα Δημοκρατία": "ND", "ΠΑ.ΣΟ.Κ": "PASOK", "Ε.ΔΗ.Κ.": "EDHK",
    "ΚΚΕ": "KKE", "ΚΚΕ (εσωτ.)": "KKE Interior",
}
PARTY_ORDER = ["ND", "PASOK", "EDHK", "KKE", "KKE Interior"]
EXCLUDE_ROWS = [
    {"column": "topic", "values": ["outliers"]},
    {"column": "party", "values": ["nan", "Unknown", "Ε.Δ.Α.",
                                   "Κόμμα Σοσιαλιστικής Πρωτοβουλίας"]},
    {"column": "topic", "values": ["nan", "Unknown"]},
]

# =====================
# ====== CODE =========
# =====================
import pandas as pd


def _apply_filters(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for rule in EXCLUDE_ROWS:
        col = rule["column"]
        if col not in out.columns:
            continue
        s = out[col].astype(str).str.casefold()
        bad = [str(v).casefold() for v in rule["values"]]
        out = out.loc[~s.isin(bad)].copy()
    return out


def main():
    df = pd.read_csv(HYBRID_CSV, encoding="utf-8-sig")
    full = df.copy()                            # corpus-wide values (1,009 docs)
    analytic = _apply_filters(df)
    if "party" in analytic.columns:
        analytic["party"] = analytic["party"].replace(PARTY_RENAME)
    analytic = analytic[analytic["party"].isin(PARTY_ORDER)].copy()

    # POS rates -- spaCy-derived (unchanged from original paper); we
    # reproduce them here as a sanity check that the hybrid hasn't
    # accidentally moved them.
    pos_keys = ["pos_NOUN", "pos_VERB", "pos_ADJ", "pos_ADV", "pos_ADP",
                "pos_DET", "pos_PRON", "pos_AUX", "pos_PROPN",
                "pos_CCONJ", "pos_SCONJ", "pos_PART", "pos_NUM"]
    pos_keys = [k for k in pos_keys if k in full.columns]

    # Case rates (Stanza-sourced under hybrid; spaCy original kept as _spacy).
    case_keys = ["case_Nom", "case_Acc", "case_Gen", "case_Dat", "case_Voc"]

    # Verb-internal rates
    verb_keys = ["tense_Pres", "tense_Past", "tense_Aor",
                 "aspect_Imp", "aspect_Perf",
                 "mood_Ind", "mood_Imp", "mood_Sub", "mood_Opt"]

    sections = []

    def _add_section(title, keys, frame):
        rows = []
        for k in keys:
            if k not in frame.columns:
                continue
            mean = float(pd.to_numeric(frame[k], errors="coerce").mean())
            rows.append({"section": title, "feature": k,
                         "mean_pct": round(mean, 2)})
        return rows

    sections += _add_section("POS (spaCy)", pos_keys, full)
    sections += _add_section("Case (HYBRID = Stanza)", case_keys, full)
    if any(f"{k}_spacy" in full.columns for k in case_keys):
        sections += _add_section("Case (spaCy original, for comparison)",
                                  [f"{k}_spacy" for k in case_keys], full)
    sections += _add_section("Verb-internal (HYBRID = Stanza)",
                              verb_keys, full)
    if any(f"{k}_spacy" in full.columns for k in verb_keys):
        sections += _add_section("Verb-internal (spaCy original, for comparison)",
                                  [f"{k}_spacy" for k in verb_keys], full)

    df_out = pd.DataFrame(sections)
    df_out.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    # Renormalise the case rates as percentages of caseable tokens (so
    # they sum to 100, the way they are reported in the manuscript).
    def _caseable_norm(frame, kind="hybrid"):
        cols = ["case_Nom", "case_Acc", "case_Gen", "case_Dat", "case_Voc"]
        if kind == "spacy":
            cols = [f"{c}_spacy" for c in cols]
        cols = [c for c in cols if c in frame.columns]
        sub = pd.to_numeric(frame[cols].mean(), errors="coerce")
        total = sub.sum()
        if total == 0:
            return None
        return (sub / total * 100).round(2)

    norm_h  = _caseable_norm(full, "hybrid")
    norm_sp = _caseable_norm(full, "spacy")

    # Per-party means under the hybrid for the canonical features
    cols_pp = pos_keys + case_keys + verb_keys
    cols_pp = [c for c in cols_pp if c in analytic.columns]
    per_party = (analytic.groupby("party")[cols_pp].mean().round(2)
                          .reindex(PARTY_ORDER))

    # ---- write a paste-ready text summary ----
    out_lines = []
    out_lines.append("=" * 78)
    out_lines.append("Hybrid pipeline corpus-wide morphological statistics")
    out_lines.append("=" * 78)
    out_lines.append(f"Documents:  {len(full)} validated   "
                      f"(analytic sample for party comparisons: {len(analytic)})")
    out_lines.append("")
    out_lines.append("--- POS distribution (% of word-like tokens, spaCy-derived) ---")
    out_lines.append("These are unchanged from the original paper because POS comes")
    out_lines.append("from spaCy in the hybrid pipeline.")
    for k in pos_keys:
        if k in full.columns:
            v = pd.to_numeric(full[k], errors="coerce").mean()
            out_lines.append(f"  {k:<14s} {v:6.2f}%")

    out_lines.append("")
    out_lines.append("--- Case distribution (% of word-like tokens) ---")
    out_lines.append("Hybrid (Stanza grc) values:")
    for k in case_keys:
        if k in full.columns:
            v = pd.to_numeric(full[k], errors="coerce").mean()
            out_lines.append(f"  {k:<14s} {v:6.2f}%")
    if f"{case_keys[0]}_spacy" in full.columns:
        out_lines.append("Original spaCy values (for comparison):")
        for k in case_keys:
            sk = f"{k}_spacy"
            if sk in full.columns:
                v = pd.to_numeric(full[sk], errors="coerce").mean()
                out_lines.append(f"  {sk:<14s} {v:6.2f}%")

    out_lines.append("")
    out_lines.append("--- Case distribution renormalised (% of caseable tokens) ---")
    out_lines.append("This is how the paper currently reports the cases.")
    if norm_h is not None:
        out_lines.append("Hybrid (Stanza grc):")
        for c, v in norm_h.items():
            out_lines.append(f"  {c:<14s} {v:6.2f}%")
        out_lines.append(f"  total          {norm_h.sum():6.2f}%")
    if norm_sp is not None:
        out_lines.append("Original spaCy:")
        for c, v in norm_sp.items():
            out_lines.append(f"  {c:<14s} {v:6.2f}%")
        out_lines.append(f"  total          {norm_sp.sum():6.2f}%")

    out_lines.append("")
    out_lines.append("--- Verb-internal: tense / aspect / mood (% of verbs) ---")
    out_lines.append("Hybrid (Stanza grc) values:")
    for k in verb_keys:
        if k in full.columns:
            v = pd.to_numeric(full[k], errors="coerce").mean()
            out_lines.append(f"  {k:<14s} {v:6.2f}%")
    if f"{verb_keys[0]}_spacy" in full.columns:
        out_lines.append("Original spaCy values (for comparison):")
        for k in verb_keys:
            sk = f"{k}_spacy"
            if sk in full.columns:
                v = pd.to_numeric(full[sk], errors="coerce").mean()
                out_lines.append(f"  {sk:<14s} {v:6.2f}%")

    out_lines.append("")
    out_lines.append("--- Per-party means (analytic sample, hybrid features) ---")
    out_lines.append(per_party.to_string())

    OUT_TXT.write_text("\n".join(out_lines), encoding="utf-8")

    # Console output
    for line in out_lines:
        print(line)
    print()
    print(f"  Wrote {OUT_CSV}")
    print(f"  Wrote {OUT_TXT}")


if __name__ == "__main__":
    main()
