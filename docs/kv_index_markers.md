# The Katharevousa register index (`kv_index`)

The `kv_index` is the unweighted mean of fourteen per-token rates, one per
diagnostic surface marker. Each marker is matched on the raw, pre-monotonised
text using a case-insensitive regular expression, so polytonic and monotonic
spellings of the same form are both captured. The index is computed entirely
without the spaCy or Stanza taggers, and is therefore unaffected by the
domain-mismatch concerns that motivate the hybrid pipeline.

## The fourteen markers

| # | Marker (Greek) | Transliteration (ISO 843) | Gloss | Demotic equivalent | Category |
|---|---|---|---|---|---|
| 1 | ὅστις | hóstis | 'who, which' | ο οποίος / που | Relative pronoun |
| 2 | οὖν | oûn | 'therefore' | επομένως / άρα | Conjunction |
| 3 | διό | dió | 'wherefore' | γι' αυτό | Conjunction |
| 4 | διότι | dióti | 'because' | γιατί / επειδή | Conjunction |
| 5 | εἰς | eis | 'to, into' | σε | Preposition |
| 6 | διά | diá | 'through, by' | με / για | Preposition |
| 7 | ὑπέρ | hypér | 'for, on behalf of' | για / πάνω από | Preposition |
| 8 | ἐκ | ek | 'from, out of' | από | Preposition |
| 9 | πρός | prós | 'to, towards' | σε / προς | Preposition |
| 10 | –ουσι(ν) | -ousi(n) | 3pl present indicative | –ουν / –άνε | Verbal ending |
| 11 | –ναι | -nai | infinitive / nominalised | periphrasis with να | Verbal ending |
| 12 | –θείς / –θείσα / –θέν | -theís / -theísa / -thén | aorist-passive participle | –θηκε / periphrasis | Participial ending |
| 13 | –ων / –ουσα / –ον | -ōn / -ousa / -on | present-active / aorist participle | –οντας / periphrasis | Participial ending |
| 14 | ου / οὐκ / οὐχ | ou / ouk / oukh | 'not' | δεν | Negation particle |

## Counting and normalisation

For each document, every marker is counted by its dedicated regex pattern
applied to the raw text. The per-document count is then divided by `n_tokens`,
where `n_tokens` is the number of word-like Unicode tokens (matched by the
regex `\w+`) in the document. The composite `kv_index` is the **unweighted
arithmetic mean of the fourteen resulting per-token rates**.

A separate complementary measure, the **ou/δεν ratio**, is reported alongside
the index but does not enter into the composite. It is computed as the count
of archaic-negation tokens divided by the count of δεν, with the denominator
floored at one to handle documents containing no δεν.

## Implementation

See `feature_extraction/stylometrics_extractor.py`. The patterns are stored in
the dictionary `KATHAREVOUSA_PATTERNS` and counted by the `katharevousa_markers()`
function.

## Why the index is *not* a categorical Katharevousa-vs-Demotic classifier

All texts in the corpus belong to a formal parliamentary register that takes
Katharevousa as its default. The index does **not** classify documents
categorically as Katharevousa or Demotic; it measures the relative density of
Katharevousa-associated markers, allowing graded comparisons of register
modulation across parties, topics, and time. The party-level differences
reported in the paper (with ND highest and KKE lowest on the index) describe
the *amount* of archaising surface morphology used, not whether a document is
"in Katharevousa" in some discrete sense.
