# `data/Data.xlsx` — column schema

The pipeline reads a single Excel file at `data/Data.xlsx` whose first
worksheet contains one row per parliamentary question. Researchers wishing to
reproduce the analysis on alternative corpora should provide a file with the
columns described below.

## Required columns (consumed by the pipeline)

| Column | Type | Notes |
|---|---|---|
| `text` | string | The full text of the parliamentary question, as produced by the OCR pipeline. May contain polytonic accents; the script normalises automatically. |
| `party` | string | Party affiliation of the submitting MP. Greek-script names are normalised to a canonical English label by the rename map at the top of each analysis script (`Νέα Δημοκρατία` → `ND`, `ΠΑ.ΣΟ.Κ` → `PASOK`, `Ε.ΔΗ.Κ.` → `EDHK`, `ΚΚΕ` → `KKE`, `ΚΚΕ (εσωτ.)` → `KKE Interior`). |
| `Submitter` | string | MP name(s); used for diagnostics and per-MP summaries. Free-form. |
| `topic` / `topic_label` | string | Populated by the BERTopic pipeline (Stage 2). Documents assigned to topic `-1` ("Outliers") are excluded from party-level analyses. |

## Optional columns produced by the pipeline (not required as input)

The remaining ~150 columns are written *by* the scripts in this repository.
A user starting from raw OCR'd text needs only the four columns above; the
extractors will populate the rest.

Examples of populated columns:

- POS rates: `pos_NOUN`, `pos_VERB`, `pos_ADJ`, `pos_ADV`, `pos_ADP`, `pos_DET`, `pos_PRON`, etc.
- Case rates: `case_Nom`, `case_Acc`, `case_Gen`, `case_Dat`, `case_Voc`, plus `case_entropy`.
- Tense / aspect / mood rates: `tense_Pres`, `tense_Past`, `aspect_Imp`, `aspect_Perf`, `mood_Ind`, `mood_Imp`, etc.
- Dependency relations: `dep_rel_*` (one column per UD relation).
- Lexical diversity: `L_TTR`, `L_MTLD`, `L_HDD`, `L_MATTR`, `L_Yule_K`.
- Katharevousa register index and components: `kv_index`, `kv_ostis`, `kv_eis_prep`, `kv_oun`, `kv_dio`, `kv_dioti`, `kv_dia`, `kv_uper`, `kv_ek`, `kv_pros`, `kv_ousi`, `kv_nai_inf`, `kv_theis_part`, `kv_wn_part`, `kv_archaic_neg_ou`, `kv_ou_den_ratio`.
- Sentiment: `sent_label`, `sent_score`, `sent_pos_prob`, `sent_neu_prob`, `sent_neg_prob`, `sent_confidence`.
- Emotion vectors: `sent_emotion_joy`, `sent_emotion_sadness`, `sent_emotion_anger`, `sent_emotion_fear`, `sent_emotion_disgust`, `sent_emotion_surprise`, `sent_emotion_trust`, `sent_emotion_anticipation`.

## Filter rules

The party-level analysis sample (n = 646) is constructed from the validated
1,009-document corpus by applying these filters in order:

1. Drop documents whose BERTopic assignment is the residual cluster `−1`
   ("Outliers").
2. Drop documents from parties with fewer than 50 surviving documents in the
   archive (in this corpus: EDA and KSP, plus rows with missing or
   `Unknown` party labels).
3. Drop rows whose topic label is missing or `Unknown` for any reason.

The same filter logic is implemented identically in every analysis script;
search for `EXCLUDE_ROWS` near the top of each file to see the rules in code.
