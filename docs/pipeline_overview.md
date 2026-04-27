# Pipeline overview

The analysis pipeline is organised as a directed sequence of feature
extractors, statistical tests, and appendix builders. This document gives a
narrative tour of each stage, how it consumes the previous one's output, and
where to look in the paper.

```
                   raw OCR text (Data.xlsx, column `text`)
                                  |
         +------------------------+------------------------+
         |                        |                        |
         v                        v                        v
 stylometrics_extractor    bertopic_pipeline       sentiment_validation_tool
  (spaCy + kv_index +       (BERTopic + GPT-4o-     (Tkinter GUI for blind
   GPT-4o sentiment)         mini topic labels)      human annotation)
         |                        |                        |
         |                        |                        +--> kappa vs GPT-4o
         |                        v
         |                  topic assignments,
         |                  topic labels
         |                        |
         v                        v
   data/Data.xlsx           data/Data.xlsx (with
   (167+ feature             topic + topic_label
   columns including          columns)
   spaCy POS, case,
   tense, aspect, mood,
   kv_index, sentiment,
   emotion, lexical
   diversity, etc.)
         |
         v
 stanza_extractor (Stanza grc PROIEL on the same 1,009 documents)
         |
         v
 hybrid_pipeline (route case + tense from Stanza, everything else from spaCy)
         |
         v
 update_kv_index (one-off: bring kv_index in line with the 14-marker
 definition reported in Table 1 of the paper)
         |
         v
 kruskal_wallis_tests   --> Appendix A (Tables A1-A5)
 three_pipeline_validation --> Appendix C (Table C1, dative diagnostic)
 kw_compare_pipelines  --> Appendix C (Table C3 robustness)
 hybrid_corpus_stats   --> Appendix C.5 corpus-wide hybrid stats
         |
         v
 appendices/build_appendix_b.py  --> Appendix B Word file
 appendices/build_appendix_c.py  --> Appendix C Word file
```

## Stage-by-stage notes

### 1. Stylometric feature extraction (`feature_extraction/stylometrics_extractor.py`)

Loads each document from `data/Data.xlsx`, runs spaCy `el_core_news_lg` after
polytonic-to-monotonic normalisation, and produces 167 stylometric and
linguistic features per document. POS, case, tense, aspect, mood, dependency
relations, lemmas, lexical-diversity scores (TTR / MTLD / HD-D / MATTR), the
`kv_index`, and (if `OPENAI_API_KEY` is set) sentiment and emotion fields are
all written back into `data/Data.xlsx`.

### 2. BERTopic topic modelling (`topic_modeling/bertopic_pipeline.py`)

Generates topic-aware embeddings with `paraphrase-multilingual-mpnet-base-v2`,
reduces with UMAP, clusters with HDBSCAN (`min_cluster_size=15`), produces
c-TF-IDF topic representations, and submits the top ten keywords per topic to
`gpt-4o-mini` for a Greek topic label. Outputs the model, document-topic
assignments, topic-info table, and several diagnostic plots into
`outputs/topic_modeling/`.

### 3. Stanza Ancient Greek extraction (`feature_extraction/stanza_extractor.py`)

Re-extracts POS, case, tense/aspect/mood, dependency relations, and lemma
information for every document with Stanza's `grc` PROIEL pipeline (Universal
Dependencies; NT Koine + Herodotus training data). Output is parallel to the
spaCy table and written to
`outputs/ancient_greek_validation/Data_stanza_features.csv`.

### 4. Hybrid pipeline (`feature_extraction/hybrid_pipeline.py`)

Combines the spaCy and Stanza tables into a single `Data_hybrid_features.csv`
by routing each kind of feature to the model whose training distribution is
the closer match for the linguistic phenomenon at hand. Specifically: case
(Nom / Acc / Gen / Dat / Voc + entropy) and tense come from Stanza; POS,
dependency, lemma, lexical, aspect, mood come from spaCy; everything else is
tagger-independent and unchanged.

### 5. Statistical tests (`analysis/kruskal_wallis_tests.py`)

Runs the Kruskal-Wallis omnibus tests with within-family Holm correction on
the analytic sample (n = 646 across five parties), reports effect sizes
(epsilon-squared), and runs Dunn's post-hoc pairwise contrasts where the
omnibus is significant. Produces Appendix A Tables A1-A5.

### 6. Cross-pipeline robustness (`analysis/kw_compare_pipelines.py` and
`analysis/three_pipeline_validation.py`)

Re-runs the same Kruskal-Wallis battery on the Stanza-extracted features
to demonstrate which findings survive a tagger swap (Appendix C, Table C3).
The three-pipeline-validation script additionally produces per-document
Pearson correlations and per-party Spearman rank correlations between
spaCy, Stanza PROIEL, and Stanza Perseus on a 200-document stratified sample
(Appendix C, Table C1, plus the dative-case diagnostic in Table C2).

### 7. Appendix builders (`appendices/`)

The Word-format appendices are emitted by dedicated builder scripts that
read the relevant CSV outputs and produce a self-contained `.docx` ready to
be inserted into the manuscript. Each appendix has a single corresponding
builder.
