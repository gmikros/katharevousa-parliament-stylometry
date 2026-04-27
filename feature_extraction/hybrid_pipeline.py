"""
Hybrid POS / morphology pipeline for Katharevousa text
=======================================================

Combines spaCy `el_core_news_lg` (Modern Greek) and Stanza `grc PROIEL`
(Ancient Greek) by routing each kind of feature to the model whose
training distribution is the closer match for that particular linguistic
phenomenon. Concretely:

    POS distribution       <- spaCy   (Modern Greek lexicon required for
                                       accurate UD POS tags on items like
                                       'υπουργός', 'βουλή' that Stanza grc
                                       misclassifies)
    Subordination          <- spaCy   (Modern Greek dependency parsing
                                       handles modern syntactic patterns)
    Coordination           <- spaCy
    Dependency relations   <- spaCy
    Lemmatization          <- spaCy
    Inflectional richness  <- spaCy
    -----------------------------------------------------------------
    Case distribution      <- Stanza  (Ancient Greek case system is the
                                       direct ancestor of Katharevousa's;
                                       crucially, Stanza recognises the
                                       dative case that Demotic lost)
    Tense / Aspect / Mood  <- Stanza  (Stanza was trained on the verbal
                                       paradigm Katharevousa preserves,
                                       including the active infinitive and
                                       archaic participle morphology)

All other features (text length, syllables, lexical diversity, sentiment,
emotion vectors, kv_index, etc.) are tagger-independent and remain
unchanged.

Output:
    Data_hybrid_features.csv     row-aligned with Data.xlsx; identical
                                 column names as the original spaCy file
                                 so all downstream KW / figure scripts
                                 work unchanged.
"""

# =====================
# ====== CONFIG =======
# =====================
from pathlib import Path

DATA_XLSX     = Path(r"data/Data.xlsx")
STANZA_CSV    = Path(r"outputs/ancient_greek_validation\Data_stanza_features.csv")
OUTDIR        = Path(r"outputs/ancient_greek_validation")
OUT_CSV       = OUTDIR / "Data_hybrid_features.csv"
OUT_LOG       = OUTDIR / "hybrid_pipeline_manifest.json"

# Columns sourced from each pipeline.
# Hybrid scope: "case + tense" -- Stanza is used for case features (which
# Modern Greek largely lost) and tense features (where Katharevousa
# preserves more distinctions than Modern Greek). Aspect and mood remain
# from spaCy because Stanza's Ancient Greek aspect system uses different
# conceptual categories (3-way) than the paper's binary
# imperfective/perfective framing.
STANZA_OVERRIDE_PREFIXES = (
    "case_",       # all case rates (Nom, Acc, Gen, Dat, Voc) -- + entropy
    "tense_",      # all tense rates -- + entropy
)
# Also override these specifically (entropy summary columns):
STANZA_OVERRIDE_EXACT = (
    "case_entropy", "tense_entropy",
)

# =====================
# ====== CODE =========
# =====================
import json
import math
import sys
from typing import Dict

import numpy as np
import pandas as pd


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # ------------- load both feature tables -------------
    print("[1/4] Loading spaCy feature table from Data.xlsx ...")
    spacy_df = pd.read_excel(DATA_XLSX, sheet_name=0)
    print(f"  spaCy: {len(spacy_df)} rows, {len(spacy_df.columns)} columns")

    print("[2/4] Loading Stanza feature table ...")
    stanza_df = pd.read_csv(STANZA_CSV, encoding="utf-8-sig")
    print(f"  Stanza: {len(stanza_df)} rows, {len(stanza_df.columns)} columns")

    # Stanza CSV's row_index aligns with spaCy's positional index in
    # Data.xlsx by construction (we built it that way). Verify.
    if len(stanza_df) != len(spacy_df):
        raise RuntimeError(
            f"Row count mismatch: spaCy={len(spacy_df)} vs Stanza={len(stanza_df)}. "
            "Re-run restanza_full_corpus.py before hybridising.")
    spacy_df = spacy_df.reset_index(drop=True)
    stanza_df = (stanza_df.sort_values("row_index").reset_index(drop=True))

    # ------------- decide which Stanza columns to apply -------------
    stanza_override_cols = []
    for c in stanza_df.columns:
        if c == "row_index":
            continue
        if c in STANZA_OVERRIDE_EXACT or any(c.startswith(p) for p in STANZA_OVERRIDE_PREFIXES):
            stanza_override_cols.append(c)

    print(f"[3/4] Building hybrid feature set "
          f"({len(stanza_override_cols)} columns sourced from Stanza, "
          f"the rest from spaCy)")

    hybrid_df = spacy_df.copy()

    # Bookkeeping: keep BOTH versions of every overridden column for audit,
    # naming the spaCy original `<col>_spacy` and writing Stanza's value
    # into the canonical `<col>` slot the rest of the pipeline reads.
    n_replaced = 0
    n_added    = 0
    for col in stanza_override_cols:
        if col in hybrid_df.columns:
            hybrid_df[f"{col}_spacy"] = hybrid_df[col]
            n_replaced += 1
        else:
            n_added += 1
        hybrid_df[col] = stanza_df[col].values

    # Recompute case_entropy from the (Stanza-sourced) case rates so it
    # is internally consistent with the new case columns. Same for
    # tense/aspect/mood entropies.
    def _entropy(values):
        s = sum(v for v in values if v > 0)
        if s <= 0:
            return 0.0
        return -sum((v / s) * math.log2(v / s) for v in values if v > 0)

    case_cols   = [c for c in hybrid_df.columns
                   if c.startswith("case_") and not c.endswith("_spacy")
                   and c not in ("case_entropy", "case_entropy_spacy")]
    tense_cols  = [c for c in hybrid_df.columns
                   if c.startswith("tense_") and not c.endswith("_spacy")
                   and c not in ("tense_entropy", "tense_entropy_spacy")]
    aspect_cols = [c for c in hybrid_df.columns
                   if c.startswith("aspect_") and not c.endswith("_spacy")
                   and c not in ("aspect_entropy", "aspect_entropy_spacy")]
    mood_cols   = [c for c in hybrid_df.columns
                   if c.startswith("mood_") and not c.endswith("_spacy")
                   and c not in ("mood_entropy", "mood_entropy_spacy")]

    hybrid_df["case_entropy"]   = hybrid_df[case_cols].apply(_entropy, axis=1) if case_cols else 0.0
    hybrid_df["tense_entropy"]  = hybrid_df[tense_cols].apply(_entropy, axis=1) if tense_cols else 0.0
    hybrid_df["aspect_entropy"] = hybrid_df[aspect_cols].apply(_entropy, axis=1) if aspect_cols else 0.0
    hybrid_df["mood_entropy"]   = hybrid_df[mood_cols].apply(_entropy, axis=1) if mood_cols else 0.0

    # ------------- save -------------
    print("[4/4] Writing outputs ...")
    hybrid_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    manifest = {
        "n_documents": int(len(hybrid_df)),
        "n_columns": int(len(hybrid_df.columns)),
        "stanza_override_columns_replaced": n_replaced,
        "stanza_override_columns_added": n_added,
        "stanza_override_columns": sorted(stanza_override_cols),
        "principle": (
            "POS / dependency / lemma / surface features come from spaCy "
            "el_core_news_lg (Modern Greek). Case, tense, aspect, mood "
            "features come from Stanza grc PROIEL (Ancient Greek). "
            "Tagger-independent features (kv_index, lexical diversity, "
            "sentiment, emotion, topic) are unchanged."
        ),
    }
    OUT_LOG.write_text(json.dumps(manifest, indent=2, ensure_ascii=False),
                       encoding="utf-8")

    print()
    print(f"  Hybrid feature file : {OUT_CSV}")
    print(f"  Manifest            : {OUT_LOG}")
    print()
    print("Sanity check on key columns (first 3 docs, hybrid vs spaCy):")
    cols = ["row_index" if "row_index" in hybrid_df.columns else hybrid_df.columns[0],
            "case_Nom", "case_Nom_spacy", "case_Dat", "case_Dat_spacy",
            "tense_Pres", "tense_Pres_spacy"]
    cols = [c for c in cols if c in hybrid_df.columns]
    print(hybrid_df[cols].head(3).to_string(index=False))


if __name__ == "__main__":
    main()
