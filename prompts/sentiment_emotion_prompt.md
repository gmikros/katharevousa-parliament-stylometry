# Sentiment + emotion analysis prompt

Used by `feature_extraction/stylometrics_extractor.py` to obtain document-level
sentiment, sentiment score, three-way probability distribution, eight
Plutchik-style emotion intensities, and a self-reported confidence value from
OpenAI GPT-4o.

The full sentence inventory of each document is submitted in a single prompt,
labelled `S1, S2, ..., Sn`. The model emits one document-level JSON object;
aggregation across sentences is delegated to the model rather than performed
by an external rule. Caps of 300 sentences and 80,000 characters per document
are applied as safety thresholds; in the present corpus they were never
engaged.

## Verbatim user prompt (exactly as sent)

```
You are a multilingual sentiment analysis engine with expertise in Greek.
Given a set of sentences (S1..Sn) from the same document, infer the OVERALL
sentiment of the document. Output ONLY a compact JSON object matching this
schema and nothing else:
{
  "label": one of ["positive", "neutral", "negative", "mixed"],
  "score": number between -1 (very negative) and 1 (very positive),
  "probabilities": { "positive": number, "neutral": number, "negative": number },
  "emotions": { "joy": number, "sadness": number, "anger": number, "fear": number, "disgust": number, "surprise": number, "trust": number, "anticipation": number },
  "confidence": number between 0 and 1
}
The sentences are:
S1: <sentence 1>
S2: <sentence 2>
...
Sn: <sentence n>
```

## Model parameters

- Model: `gpt-4o`
- Temperature: 0
- Response format: JSON object (constrained)
- Max output tokens: 800

## Validation

Validated against a 100-document blind human annotation (Cohen's κ = 0.51 on
the four-way scheme; weighted κ = 0.64 on the three-way polarity ordering).
See Appendix C of the paper and `sentiment/sentiment_validation_tool.py` for
the validation tool.
