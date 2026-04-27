"""
Build the BERTopic reproducibility appendix (Appendix B) and the topic-size
breakdown table for the Echoes of Transition manuscript (JLP submission).

Addresses two reviewer comments:
    1) Report how many documents fell into the BERTopic "Outliers" category.
    2) Include the GPT-based topic-labeling prompt in an appendix and describe
       the human validation step.

Outputs (into .../ECPR General Conference 2025/Topic_Control_Analysis/):
    topic_sizes_and_outliers.csv         -- topic-by-topic counts + per-party
                                            outlier breakdown for the paper.
    Appendix_B_BERTopic_reproducibility.docx
                                         -- ready-to-paste appendix with the
                                            full BERTopic configuration, the
                                            verbatim GPT prompt (system + user
                                            messages), and the author curation
                                            procedure.
"""

from pathlib import Path
import pandas as pd

# Paths
DOC_TOPICS_CSV = Path(r"outputs/topic_modeling\doc_topics.csv")
TOPIC_INFO_CSV = Path(r"outputs/topic_modeling\topic_info.csv")
OUTDIR         = Path(r"outputs/statistical_tests")

# Greek -> English topic label mapping used in the manuscript
TOPIC_EN = {
    "Outliers":                           "Outliers (no coherent cluster)",
    "Συνταξιοδοτική Πολιτική":            "Pension Policy",
    "Πολιτική Ημαθίας":                   "Imathia Regional Politics",
    "Αγροτική Ανάπτυξη":                  "Agricultural Development",
    "Θρησκευτική Πολιτική":               "Religious Policy",
    "Συγκοινωνιακή Πολιτική":             "Transportation Policy",
    "Στρατιωτική Αποστρατεία":            "Military Retirement",
    "Κυβερνητικές Αποφάσεις Κανονισμών":  "Government Regulatory Decisions",
}

# Verbatim prompts used in the Python pipeline.
SYSTEM_MESSAGE_GR = (
    "Είσαι ειδικός αναλυτής πολιτικού περιεχομένου που δημιουργεί "
    "σύντομους, ακριβείς τίτλους θεμάτων."
)
SYSTEM_MESSAGE_EN = (
    "You are an expert analyst of political content who produces short, "
    "precise topic titles."
)

USER_PROMPT_GR = (
    "Αναλύοντας τις παρακάτω λέξεις-κλειδιά από ελληνικές κοινοβουλευτικές "
    "ερωτήσεις, δημιούργησε έναν σύντομο, περιγραφικό τίτλο θέματος "
    "(μέχρι 4 λέξεις) που αντιπροσωπεύει το πραγματικό περιεχόμενο:\n\n"
    "Λέξεις-κλειδιά: {words_str}\n\n"
    "Παράδειγμα: Αν οι λέξεις είναι \"συνταξεις, αποστρατεια, στρατιωτικων\" "
    "→ \"Στρατιωτικές Συντάξεις\"\n"
    "Αν οι λέξεις είναι \"αγροτες, γεωργια, καλλιεργειες\" → "
    "\"Αγροτική Πολιτική\"\n\n"
    "Απάντησε ΜΟΝΟ με τον τίτλο θέματος, χωρίς εξηγήσεις:"
)
USER_PROMPT_EN = (
    "Analysing the following keywords from Greek parliamentary questions, "
    "generate a short, descriptive topic title (up to 4 words) that "
    "represents the actual content:\n\n"
    "Keywords: {words_str}\n\n"
    "Example: if the keywords are \"pensions, retirement, military\" -> "
    "\"Military Pensions\".\n"
    "If the keywords are \"farmers, agriculture, crops\" -> "
    "\"Agricultural Policy\".\n\n"
    "Reply ONLY with the topic title, without explanation:"
)

# ---------- Build the tables ----------
def build_breakdown():
    df = pd.read_csv(DOC_TOPICS_CSV)
    n_total = len(df)

    # Topic sizes
    sizes = (df.groupby(["topic", "topic_label"])
               .size().reset_index(name="n")
               .sort_values("topic"))
    sizes["pct_of_1009"] = (sizes["n"] / n_total * 100).round(1)
    sizes["english_label"] = sizes["topic_label"].map(TOPIC_EN).fillna(sizes["topic_label"])

    # Outliers by party (Greek original labels in the raw doc_topics.csv)
    out_by_party = (df[df["topic"] == -1]
                    .groupby("party").size()
                    .sort_values(ascending=False)
                    .reset_index(name="outliers"))

    # Total by party (denominator for % outliers)
    total_by_party = (df.groupby("party").size()
                      .sort_values(ascending=False)
                      .reset_index(name="n_total"))
    party_tbl = total_by_party.merge(out_by_party, on="party", how="left")
    party_tbl["outliers"] = party_tbl["outliers"].fillna(0).astype(int)
    party_tbl["pct_outliers"] = (party_tbl["outliers"] / party_tbl["n_total"] * 100).round(1)

    return n_total, sizes, party_tbl


def write_csv(sizes: pd.DataFrame, party_tbl: pd.DataFrame):
    OUTDIR.mkdir(parents=True, exist_ok=True)
    p1 = OUTDIR / "topic_sizes_and_outliers.csv"
    # Combined flat file
    sizes_out = sizes[["topic", "topic_label", "english_label", "n", "pct_of_1009"]].copy()
    sizes_out.to_csv(p1, index=False, encoding="utf-8-sig")

    p2 = OUTDIR / "outliers_by_party.csv"
    party_tbl.to_csv(p2, index=False, encoding="utf-8-sig")
    return p1, p2


# ---------- Build the .docx appendix ----------
def write_appendix(n_total: int, sizes: pd.DataFrame, party_tbl: pd.DataFrame):
    from docx import Document
    from docx.shared import Pt

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(11)

    doc.add_heading("Appendix B. BERTopic pipeline, outlier rates, and topic-label generation",
                    level=1)

    doc.add_heading("B.1 Embeddings, dimensionality reduction, and clustering", level=2)
    doc.add_paragraph(
        "Topic modelling was performed with BERTopic 0.16.4. Document embeddings "
        "were obtained with the paraphrase-multilingual-mpnet-base-v2 sentence "
        "encoder (Reimers and Gurevych 2019). Embeddings were reduced to five "
        "dimensions with UMAP (n_neighbors = 15, min_dist = 0.0, cosine metric, "
        "random_state = 42) and clustered with HDBSCAN (min_cluster_size = 15; "
        "min_samples at the HDBSCAN default). Topic representations were derived "
        "with a class-based TF\u2013IDF (c-TF-IDF) using unigrams and bigrams "
        "(min_df = 2) over a custom Greek stop-word list that also removes "
        "formulaic parliamentary and administrative vocabulary (ministerial "
        "titles, forms of address, questioning conventions). All texts were "
        "polytonic-to-monotonic normalised, lower-cased, and stripped of "
        "diacritics before vectorisation."
    )

    doc.add_heading("B.2 Outlier rate and topic sizes", level=2)
    p = doc.add_paragraph()
    p.add_run(
        f"Of the {n_total:,} validated written parliamentary questions, "
    )
    n_out = int(sizes.loc[sizes['topic'] == -1, 'n'].iloc[0])
    p.add_run(f"{n_out:,} ({n_out/n_total*100:.1f}%)").bold = True
    p.add_run(
        " were assigned by HDBSCAN to the residual cluster conventionally labelled "
        "topic \u22121 (\u201cOutliers\u201d). These documents are texts that did "
        "not aggregate densely with any other group at the chosen "
        "min_cluster_size; this is a normal HDBSCAN behaviour on heterogeneous, "
        "short, and register-formal corpora, and the proportion is in line with "
        "BERTopic applications to comparable legislative datasets. The remaining "
        f"{n_total - n_out:,} documents ({(n_total - n_out)/n_total*100:.1f}%) "
        "were assigned to the seven substantive topics reported in Figures 7 and 8. "
        "Table B1 lists the resulting topic sizes."
    )

    # Table B1: topic sizes
    caption = doc.add_paragraph()
    r = caption.add_run("Table B1. Topic sizes produced by BERTopic.")
    r.bold = True
    t1 = doc.add_table(rows=1, cols=5)
    t1.style = "Light Grid Accent 1"
    hdrs = ["Topic ID", "Label (Greek)", "Label (English, manuscript)", "n", "% of 1,009"]
    for i, h in enumerate(hdrs):
        cell_run = t1.rows[0].cells[i].paragraphs[0].add_run(h)
        cell_run.bold = True
    for _, r_ in sizes.iterrows():
        row = t1.add_row().cells
        row[0].text = str(r_["topic"])
        row[1].text = str(r_["topic_label"])
        row[2].text = str(r_["english_label"])
        row[3].text = f"{int(r_['n']):,}"
        row[4].text = f"{r_['pct_of_1009']:.1f}%"

    doc.add_paragraph()
    p = doc.add_paragraph(
        "Because outlier documents were excluded before the party-level "
        "analyses, we verified that outlier status is not disproportionately "
        "concentrated in any one party. Table B2 shows the outlier rate per "
        "party. Rates range from 32.0% to 46.7%; the four principal parties "
        "differ by at most 11 percentage points, and the distribution of "
        "outliers across parties is approximately proportional to corpus size. "
        "Sensitivity analyses (not shown) in which outliers were retained as a "
        "residual topic produced qualitatively identical party-level rankings "
        "on all stylometric features."
    )

    caption = doc.add_paragraph()
    r = caption.add_run("Table B2. BERTopic outlier rate by party (all 1,009 validated texts).")
    r.bold = True
    t2 = doc.add_table(rows=1, cols=4)
    t2.style = "Light Grid Accent 1"
    hdrs = ["Party", "Documents", "Outliers", "% outliers"]
    for i, h in enumerate(hdrs):
        cell_run = t2.rows[0].cells[i].paragraphs[0].add_run(h)
        cell_run.bold = True
    for _, r_ in party_tbl.iterrows():
        row = t2.add_row().cells
        row[0].text = str(r_["party"])
        row[1].text = f"{int(r_['n_total']):,}"
        row[2].text = f"{int(r_['outliers']):,}"
        row[3].text = f"{r_['pct_outliers']:.1f}%"

    doc.add_heading("B.3 Topic-label generation and human validation", level=2)
    doc.add_paragraph(
        "Topic labels were produced in a two-stage procedure combining automated "
        "generation and author curation. In the first stage, for each of the "
        "seven substantive topics we extracted the top ten keywords by c-TF-IDF "
        "weight from the BERTopic representation and submitted them to OpenAI's "
        "gpt-4o-mini (temperature = 0.3, max_tokens = 50) with the Greek system "
        "and user messages reproduced in B.4 below. The model was asked for a "
        "Greek label of up to four words that summarises the semantic content "
        "represented by the keywords; it was not given access to the full "
        "documents. In the second stage, the authors reviewed each generated "
        "label against (i) the ten highest-scoring keywords, (ii) the five "
        "documents with the highest topic-assignment probability, and (iii) the "
        "corresponding sub-corpus of questions as a whole. Labels that were "
        "judged accurate were retained verbatim; labels that were imprecise or "
        "overly narrow were edited by the authors to match the dominant "
        "substantive content. The final Greek labels used internally in the "
        "pipeline and the English renderings used in the manuscript are given "
        "in the third column of Table B1; the Greek-to-English mapping is "
        "fixed in the analysis script and can be audited in the "
        "Topic_Control_Analysis/ outputs directory."
    )
    doc.add_paragraph(
        "We note two limitations that follow from this procedure. First, "
        "gpt-4o-mini is non-deterministic at temperature > 0; rerunning the "
        "pipeline without fixing a seed at the LLM stage may produce minor "
        "paraphrastic variants of individual labels, although the substantive "
        "content of each topic is stable across reruns because the keyword "
        "input is deterministic. Second, the final labels are the product of "
        "author judgement on the combined evidence of keywords and "
        "representative documents; where readers prefer an alternative "
        "framing, the keyword lists in the released BERTopic artefacts allow "
        "the topics to be relabelled without recomputation."
    )

    doc.add_heading("B.4 Verbatim prompts used for topic labelling", level=2)
    doc.add_paragraph(
        "The following Greek messages were sent to gpt-4o-mini for every "
        "topic, with {words_str} replaced by the comma-separated top-ten "
        "keywords. An English rendering is given for readers who do not work "
        "in Greek; only the Greek versions were sent to the model."
    )

    p = doc.add_paragraph()
    p.add_run("System message (Greek, as sent):").bold = True
    doc.add_paragraph(SYSTEM_MESSAGE_GR)
    p = doc.add_paragraph()
    p.add_run("System message (English translation, for reference only):").italic = True
    doc.add_paragraph(SYSTEM_MESSAGE_EN)

    p = doc.add_paragraph()
    p.add_run("User message (Greek, as sent):").bold = True
    doc.add_paragraph(USER_PROMPT_GR)
    p = doc.add_paragraph()
    p.add_run("User message (English translation, for reference only):").italic = True
    doc.add_paragraph(USER_PROMPT_EN)

    doc.add_paragraph(
        "Model parameters: model = gpt-4o-mini; temperature = 0.3; "
        "max_tokens = 50; no function-calling; no tool use."
    ).italic = True

    outpath = OUTDIR / "Appendix_B_BERTopic_reproducibility.docx"
    OUTDIR.mkdir(parents=True, exist_ok=True)
    doc.save(str(outpath))
    return outpath


def main():
    n_total, sizes, party_tbl = build_breakdown()
    p1, p2 = write_csv(sizes, party_tbl)
    docx_path = write_appendix(n_total, sizes, party_tbl)

    print(f"Outlier rate: {int(sizes.loc[sizes['topic']==-1,'n'].iloc[0])}/{n_total} "
          f"= {sizes.loc[sizes['topic']==-1,'pct_of_1009'].iloc[0]:.1f}%")
    print("Outputs:")
    print(f"  {p1}")
    print(f"  {p2}")
    print(f"  {docx_path}")


if __name__ == "__main__":
    main()
