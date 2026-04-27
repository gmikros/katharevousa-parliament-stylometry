# Changelog

All notable changes to this repository are documented here. The format is
based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0] - 2026-04-27

Initial public release of the analysis pipeline that accompanies the
Digital Scholarship in the Humanities paper "Computational Stylistics of
Post-Junta Greek Parliamentary Questions: Katharevousa, Party Style, and
Democratic Reconstruction (1976-1977)" by Mikros and Fitsilis.

### Added

- **Stylometric and morphological feature extraction**
  (`feature_extraction/stylometrics_extractor.py`) producing 167 features
  per document with spaCy `el_core_news_lg`, including the fourteen-marker
  Katharevousa register index (`kv_index`).
- **Stanza grc PROIEL extractor** (`feature_extraction/stanza_extractor.py`)
  for Ancient-Greek-aware POS, case, tense, aspect, mood, and dependency
  features over the same corpus.
- **Targeted hybrid pipeline** (`feature_extraction/hybrid_pipeline.py`)
  routing case and tense features to Stanza while retaining the rest of
  the spaCy output.
- **Kruskal-Wallis party-level testing battery**
  (`analysis/kruskal_wallis_tests.py`) with within-family Holm correction,
  epsilon-squared effect sizes, and Dunn post-hoc contrasts. Outputs
  Appendix A (Tables A1-A5).
- **Cross-pipeline validation**
  (`analysis/three_pipeline_validation.py`,
  `analysis/kw_compare_pipelines.py`,
  `analysis/hybrid_corpus_stats.py`) producing the comparison data
  reported in Appendix C.
- **BERTopic configuration** (`topic_modeling/bertopic_pipeline.py`) with
  multilingual sentence embeddings, UMAP + HDBSCAN clustering, c-TF-IDF
  topic representation, and GPT-4o-mini Greek topic-label proposals
  reviewed by the authors.
- **Sentiment validation tool** (`sentiment/sentiment_validation_tool.py`)
  -- a resumable Tkinter GUI for blind annotation of a 100-document
  stratified subsample, producing Cohen's kappa and weighted-kappa
  agreement statistics against GPT-4o's automatic labels.
- **Appendix builders** (`appendices/build_appendix_b.py`,
  `appendices/build_appendix_c.py`) that emit Word-format appendices with
  tables and prose ready to drop into the manuscript.
- **Verbatim LLM prompts** (`prompts/sentiment_emotion_prompt.md`,
  `prompts/topic_label_prompt.md`) used in the paper, in Greek with
  English translation for reference.
- **Documentation** (`docs/kv_index_markers.md`,
  `docs/pipeline_overview.md`, `docs/data_schema.md`) covering the
  Katharevousa marker inventory, the stage-by-stage pipeline diagram,
  and the expected `Data.xlsx` schema.

### Notes

- The OCR-derived parliamentary corpus itself is *not* redistributed in
  this repository; institutional permissions for the Hellenic Parliament
  Historical Archive are still being negotiated. The pipeline is set up
  so that placing any Excel file with the schema in `docs/data_schema.md`
  at `data/Data.xlsx` will reproduce the analysis end-to-end.
- API keys for OpenAI must be supplied via the `OPENAI_API_KEY`
  environment variable; no key is contained in this repository.
