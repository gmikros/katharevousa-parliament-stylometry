# BERTopic topic-label generation prompt

Used by `topic_modeling/bertopic_pipeline.py` to obtain a short Greek topic
label from the top ten c-TF-IDF keywords for each substantive topic. The
model is **not** given access to the underlying documents; it sees only the
keyword list. Author review then validates each label against (i) the
keyword list, (ii) the five highest-probability documents per topic, and
(iii) the wider topic sub-corpus before the label is accepted or edited.

## System message (exactly as sent, in Greek)

```
Είσαι ειδικός αναλυτής πολιτικού περιεχομένου που δημιουργεί σύντομους,
ακριβείς τίτλους θεμάτων.
```

### English translation (for reference; not sent to the model)

> You are an expert analyst of political content who produces short,
> precise topic titles.

## User prompt (exactly as sent, in Greek)

```
Αναλύοντας τις παρακάτω λέξεις-κλειδιά από ελληνικές κοινοβουλευτικές
ερωτήσεις, δημιούργησε έναν σύντομο, περιγραφικό τίτλο θέματος (μέχρι 4
λέξεις) που αντιπροσωπεύει το πραγματικό περιεχόμενο:

Λέξεις-κλειδιά: {words_str}

Παράδειγμα: Αν οι λέξεις είναι "συνταξεις, αποστρατεια, στρατιωτικων"
→ "Στρατιωτικές Συντάξεις"
Αν οι λέξεις είναι "αγροτες, γεωργια, καλλιεργειες" → "Αγροτική Πολιτική"

Απάντησε ΜΟΝΟ με τον τίτλο θέματος, χωρίς εξηγήσεις:
```

### English translation (for reference; not sent to the model)

> Analysing the following keywords from Greek parliamentary questions,
> generate a short, descriptive topic title (up to 4 words) that represents
> the actual content:
>
> Keywords: {words_str}
>
> Example: if the keywords are "pensions, retirement, military" -> "Military
> Pensions". If the keywords are "farmers, agriculture, crops" -> "Agricultural
> Policy".
>
> Reply ONLY with the topic title, without explanation.

## Model parameters

- Model: `gpt-4o-mini`
- Temperature: 0.3
- Max output tokens: 50

## Author validation procedure

For each generated label the authors verified, in order:

1. The label faithfully describes the top ten keywords without omitting an
   obvious central concept.
2. The label is consistent with the five documents assigned the highest
   topic-membership probability under the BERTopic model.
3. The label is consistent with manual reading of a wider random sample of
   documents drawn from the topic.

Labels that failed any of these checks were edited by the authors. The final
labels used in Figs 7 and 8 of the paper are the English renderings of the
curated Greek set.
