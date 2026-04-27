"""
Re-extract spaCy-derived features using Stanza grc PROIEL on all 1,009
validated documents. Produces a parallel feature CSV in the same column
schema as the spaCy version, so the existing Kruskal-Wallis party-level
analysis can be re-run on the new features for a direct robustness check.

Outputs (under .../ECPR General Conference 2025/Ancient_Greek_Validation/):
    Data_stanza_features.csv     1,009 rows; same id columns as Data.xlsx
                                 plus stanza-derived feature columns named
                                 identically to the spaCy ones (pos_NOUN,
                                 case_Dat, tense_Pres, aspect_Imp, etc.) so
                                 they are drop-in replacements for the KW
                                 tests.
    restanza_extraction_log.json runtime stats and per-document timing.
"""

# =====================
# ====== CONFIG =======
# =====================
from pathlib import Path

DATA_XLSX = Path(r"data/Data.xlsx")
OUTDIR    = Path(r"outputs/ancient_greek_validation")
OUT_CSV   = OUTDIR / "Data_stanza_features.csv"
LOG_JSON  = OUTDIR / "restanza_extraction_log.json"

PARTY_RENAME = {
    "Νέα Δημοκρατία": "ND",
    "ΠΑ.ΣΟ.Κ":       "PASOK",
    "Ε.ΔΗ.Κ.":        "EDHK",
    "ΚΚΕ":           "KKE",
    "ΚΚΕ (εσωτ.)":    "KKE Interior",
}

# UD POS / morph values to materialise as columns. Even unobserved tags get
# a 0.0 column for clean per-document feature parity with the spaCy file.
POS_TAGS = ["NOUN", "VERB", "ADJ", "ADV", "ADP", "DET", "PRON", "AUX",
            "CCONJ", "SCONJ", "PART", "PROPN", "NUM", "INTJ", "X"]
CASES    = ["Nom", "Acc", "Gen", "Dat", "Voc"]
TENSES   = ["Pres", "Past", "Fut", "Aor", "Imp", "Perf", "Pqp"]
ASPECTS  = ["Imp", "Perf", "Prog", "Hab"]
MOODS    = ["Ind", "Imp", "Sub", "Opt", "Cnd"]

# UD subordinate-clause dependency labels used by the original script.
SUBORDINATE_DEPS = {"csubj", "ccomp", "xcomp", "advcl", "acl", "acl:relcl"}

# =====================
# ====== CODE =========
# =====================
import json
import logging
import math
import re
import time
from typing import Dict

import pandas as pd

logging.getLogger("stanza").setLevel(logging.ERROR)


def _word_like_count(text: str) -> int:
    """Same denominator as the spaCy script: regex-tokenised word-likes."""
    return len(re.findall(r"\w+", str(text), flags=re.UNICODE))


def extract_stanza_features(doc, n_tokens_word_like: int) -> Dict[str, float]:
    """
    Compute the same set of features the spaCy script writes, from a
    Stanza Document. Includes POS, case, tense/aspect/mood (within-verb),
    subordinate/coordination, and dependency-distance stats.
    """
    out: Dict[str, float] = {}

    upos_counts: Dict[str, int] = {}
    case_counts: Dict[str, int] = {}
    tense_counts: Dict[str, int] = {}
    aspect_counts: Dict[str, int] = {}
    mood_counts: Dict[str, int] = {}
    dep_counts: Dict[str, int] = {}
    sub_count = 0
    coord_count = 0
    n_verbs = 0
    distances = []
    n_sentences = 0
    lemma_forms: Dict[str, set] = {}

    for sent in doc.sentences:
        n_sentences += 1
        for w in sent.words:
            if w.upos == "PUNCT":
                continue
            upos_counts[w.upos] = upos_counts.get(w.upos, 0) + 1
            if w.upos == "VERB":
                n_verbs += 1
            # Morph features
            feats = w.feats or ""
            kv = {}
            for piece in feats.split("|"):
                if "=" in piece:
                    k, v = piece.split("=", 1)
                    kv[k] = v
            if "Case" in kv:
                case_counts[kv["Case"]] = case_counts.get(kv["Case"], 0) + 1
            if w.upos == "VERB":
                if "Tense" in kv:
                    tense_counts[kv["Tense"]] = tense_counts.get(kv["Tense"], 0) + 1
                if "Aspect" in kv:
                    aspect_counts[kv["Aspect"]] = aspect_counts.get(kv["Aspect"], 0) + 1
                if "Mood" in kv:
                    mood_counts[kv["Mood"]] = mood_counts.get(kv["Mood"], 0) + 1
            # Dependency
            dep = (w.deprel or "").lower()
            if dep:
                dep_counts[dep] = dep_counts.get(dep, 0) + 1
            if dep in SUBORDINATE_DEPS:
                sub_count += 1
            if dep == "cc":
                coord_count += 1
            # Dependency distance (token-position absolute distance to head)
            if w.head and w.head > 0:
                distances.append(abs(w.id - w.head))
            # Lemma forms
            if w.lemma:
                lemma_forms.setdefault(w.lemma, set()).add((w.text or "").lower())

    if n_tokens_word_like == 0:
        return out
    if n_sentences == 0:
        n_sentences = 1

    # POS rates (% of word-like tokens) -- 0.0 for unobserved tags
    for tag in POS_TAGS:
        out[f"pos_{tag}"] = 100.0 * upos_counts.get(tag, 0) / n_tokens_word_like
    # Case rates (% of word-like tokens)
    for c in CASES:
        out[f"case_{c}"] = 100.0 * case_counts.get(c, 0) / n_tokens_word_like
    # Case entropy
    if case_counts:
        total = sum(case_counts.values())
        out["case_entropy"] = -sum((c / total) * math.log2(c / total)
                                    for c in case_counts.values())
    else:
        out["case_entropy"] = 0.0
    # Within-verb tense/aspect/mood
    denom = max(1, n_verbs)
    for t in TENSES:
        out[f"tense_{t}"] = 100.0 * tense_counts.get(t, 0) / denom
    for a in ASPECTS:
        out[f"aspect_{a}"] = 100.0 * aspect_counts.get(a, 0) / denom
    for m in MOODS:
        out[f"mood_{m}"] = 100.0 * mood_counts.get(m, 0) / denom
    for name, dct in [("tense", tense_counts),
                      ("aspect", aspect_counts),
                      ("mood", mood_counts)]:
        if dct:
            total = sum(dct.values())
            out[f"{name}_entropy"] = -sum((c / total) * math.log2(c / total)
                                            for c in dct.values())
        else:
            out[f"{name}_entropy"] = 0.0

    # Subordination / coordination
    out["subordinate_clauses"] = float(sub_count)
    out["subordinate_clauses_per_sentence"] = sub_count / n_sentences
    out["coordination_count"] = float(coord_count)
    out["coordination_per_sentence"] = coord_count / n_sentences
    out["clause_complexity_index"] = (sub_count + coord_count) / n_sentences

    # Dependency relations as % of tokens
    for dep, c in dep_counts.items():
        # safe column name (no colons; replace with double-underscore)
        col = dep.replace(":", "__")
        out[f"dep_rel_{col}"] = 100.0 * c / n_tokens_word_like

    # Dependency distance summary
    if distances:
        mean_dep = sum(distances) / len(distances)
        out["max_dependency_distance"] = float(max(distances))
        out["dep_distances_variance"] = sum((d - mean_dep) ** 2
                                              for d in distances) / len(distances)
    # Inflectional richness (lemmas)
    inflections = [len(s) for s in lemma_forms.values()]
    if inflections:
        out["avg_inflections_per_lemma"] = sum(inflections) / len(inflections)
        out["max_inflections_per_lemma"] = float(max(inflections))
        total_inf = sum(inflections)
        out["inflection_entropy"] = -sum((c / total_inf) * math.log2(c / total_inf)
                                          for c in inflections if c > 0)

    # Bookkeeping
    out["_n_word_like"] = float(n_tokens_word_like)
    out["_n_verbs"] = float(n_verbs)
    out["_n_sentences"] = float(n_sentences)
    return out


def main():
    OUTDIR.mkdir(parents=True, exist_ok=True)

    print("[1/3] Loading corpus from Data.xlsx ...")
    df = pd.read_excel(DATA_XLSX, sheet_name=0)
    df = df.dropna(subset=["text"]).copy()
    df["text"] = df["text"].astype(str)
    df = df.reset_index(drop=False).rename(columns={"index": "row_index"})
    print(f"  loaded {len(df)} documents")

    print("[2/3] Loading Stanza grc PROIEL pipeline ...")
    import stanza
    nlp = stanza.Pipeline(
        lang="grc", package="proiel",
        processors="tokenize,pos,lemma,depparse",
        verbose=False, download_method=None,
    )

    print(f"[3/3] Extracting features (this will take ~5 min) ...")
    t_start = time.time()
    rows = []
    timings = []
    for i, r in df.iterrows():
        text = r["text"]
        n_word_like = _word_like_count(text)
        t0 = time.time()
        try:
            doc = nlp(text)
            feats = extract_stanza_features(doc, n_word_like)
        except Exception as e:
            print(f"  ! row_index={r['row_index']}: {str(e)[:120]}")
            feats = {}
        dur_ms = int((time.time() - t0) * 1000)
        timings.append(dur_ms)

        keep_id_cols = ["row_index"]
        for c in ("party", "Submitter", "topic"):
            if c in df.columns:
                keep_id_cols.append(c)
        out = {col: r[col] for col in keep_id_cols if col in r}
        out["text_len_chars"] = len(text)
        out["n_word_like"] = n_word_like
        out.update(feats)
        rows.append(out)

        if (i + 1) % 50 == 0 or i == len(df) - 1:
            print(f"  ... {i + 1} / {len(df)} done   "
                  f"(elapsed {int(time.time() - t_start)}s, "
                  f"per-doc median {int(sorted(timings)[len(timings)//2])}ms)")

    out_df = pd.DataFrame(rows)
    # Apply party renaming for parity with the rest of the pipeline
    if "party" in out_df.columns:
        out_df["party"] = out_df["party"].replace(PARTY_RENAME)

    out_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")

    log = {
        "n_documents":     int(len(df)),
        "wall_clock_s":    int(time.time() - t_start),
        "median_per_doc_ms": int(sorted(timings)[len(timings) // 2]) if timings else 0,
        "max_per_doc_ms":  int(max(timings)) if timings else 0,
        "min_per_doc_ms":  int(min(timings)) if timings else 0,
        "n_failures":      int(sum(1 for r in rows if not any(k.startswith("pos_") for k in r))),
        "feature_columns": sorted(c for c in out_df.columns
                                  if c.startswith(("pos_", "case_", "tense_",
                                                   "aspect_", "mood_", "dep_rel_"))
                                  or c in ("clause_complexity_index",
                                           "subordinate_clauses_per_sentence",
                                           "coordination_per_sentence",
                                           "case_entropy", "tense_entropy",
                                           "aspect_entropy", "mood_entropy",
                                           "max_dependency_distance",
                                           "dep_distances_variance",
                                           "avg_inflections_per_lemma",
                                           "max_inflections_per_lemma",
                                           "inflection_entropy")),
    }
    LOG_JSON.write_text(json.dumps(log, indent=2, ensure_ascii=False),
                        encoding="utf-8")

    print()
    print(f"[done] wrote {OUT_CSV}")
    print(f"[done] wrote {LOG_JSON}")
    print()
    print("Quick sanity check (first 3 rows, key columns):")
    cols_show = [c for c in ["row_index", "party", "n_word_like",
                              "pos_NOUN", "pos_VERB", "case_Dat",
                              "subordinate_clauses_per_sentence"]
                 if c in out_df.columns]
    print(out_df[cols_show].head(3).to_string(index=False))


if __name__ == "__main__":
    main()
