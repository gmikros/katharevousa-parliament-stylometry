import os
import json
import re
import math
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import pandas as pd

# Core NLP deps
try:
    import spacy
    from spacy import cli as spacy_cli
except Exception as e:  # pragma: no cover
    raise RuntimeError("spaCy is required. Please install it: pip install spacy") from e

try:
    import textdescriptives as td
except Exception:
    td = None  # We'll guard usage later

try:
    from lexical_diversity import lex_div as ld
except Exception as e:  # pragma: no cover
    raise RuntimeError("lexical_diversity is required. pip install lexical-diversity") from e

# Local utility for polytonic->monotonic conversion (handles katharevousa polytonic diacritics)
try:
    from polytonic_to_monotonic import convert_polytonic_to_monotonic
except Exception:
    convert_polytonic_to_monotonic = None

# OpenAI sentiment (optional)
try:
    from openai import OpenAI  # >=1.0 SDK
    _OPENAI_HAS_V1 = True
except Exception:
    OpenAI = None  # Guard usage later
    _OPENAI_HAS_V1 = False
try:
    import openai as openai_legacy  # legacy 0.x SDK
    _OPENAI_HAS_V0 = True
except Exception:
    openai_legacy = None
    _OPENAI_HAS_V0 = False

_SENTIMENT_WARNED = False

# Default sentiment keys to ensure stable columns in outputs even if API fails/disabled
SENTIMENT_DEFAULTS: Dict[str, float] = {
    "sent_score": 0.0,
    "sent_pos_prob": 0.0,
    "sent_neu_prob": 0.0,
    "sent_neg_prob": 0.0,
    "sent_confidence": 0.0,
    "sent_emotion_joy": 0.0,
    "sent_emotion_sadness": 0.0,
    "sent_emotion_anger": 0.0,
    "sent_emotion_fear": 0.0,
    "sent_emotion_disgust": 0.0,
    "sent_emotion_surprise": 0.0,
    "sent_emotion_trust": 0.0,
    "sent_emotion_anticipation": 0.0,
}

def _ensure_sentiment_defaults(stats: Dict[str, float]) -> None:
    """Ensure all sentiment and emotion keys exist in stats with defaults.

    Keeps existing values intact; fills only missing keys. Adds an empty label if missing.
    """
    if "sent_label" not in stats:
        stats["sent_label"] = ""
    for k, v in SENTIMENT_DEFAULTS.items():
        if k not in stats:
            stats[k] = v


# =====================
# USER CONFIG (edit me)
# =====================
# Set your local folders/paths here and run directly from the IDE.

# INPUT MODE: Choose between "folder" or "excel"
INPUT_MODE = "folder"  # "folder" for .txt files, "excel" for Excel file

# FOLDER INPUT (used when INPUT_MODE = "folder")
INPUT_DIR = r"data\ICGL 17 (2024) Cambridge\Paper (Mikos, Theodoropoulou, Fitsilis)\Corpus\annotated\Party_Split"          # folder containing .txt files (non-recursive)

# EXCEL INPUT (used when INPUT_MODE = "excel")
INPUT_EXCEL = r"data\ICGL 17 (2024) Cambridge\Paper (Mikos, Theodoropoulou, Fitsilis)\Corpus\annotated\Party_Split\party_year_classifications.csv"  # path to Excel file
TEXT_COLUMN = "text"  # column name containing the text to analyze
ID_COLUMN = "id"  # optional: column to use as identifier (if empty, uses row index)
YEAR_COLUMN = "year"  # optional: column containing year information (if empty, tries to extract from ID or uses default)

OUT_XLSX = r"data/Results.xlsx"  # output Excel file
STOPWORDS_PATH = r"data/stopwords.txt"  # optional; leave empty string to use built-in minimal Greek stopwords
POLYTONIC_MODE = "auto"  # one of: "auto", "convert", "none"
INCLUDE_TD = "minimal"  # 'none' | 'minimal' | 'full'
MAX_TOKENS_FOR_LD = 10000  # cap for lexical diversity heavy metrics

# Sentiment analysis config
ENABLE_SENTIMENT = True  # set False to disable API calls
SENTIMENT_PROVIDER = "openai"  # currently only 'openai' supported
OPENAI_MODEL = "gpt-5"  # state-of-the-art multilingual reasoning model
MAX_SENTIMENT_SENTENCES = 300  # sample at most N sentences per document for sentiment
MAX_SENTIMENT_CHARS = 80000    # and cap total characters sent to the API
# If you prefer to hardcode your OpenAI API key here, set it below. Otherwise leave empty to use env var.
HARDCODED_OPENAI_API_KEY = ""  # set via OPENAI_API_KEY env var instead


def try_load_spacy_el() -> "spacy.Language":
    """Load a Greek spaCy pipeline with graceful fallbacks and auto-download for small model."""
    try:
        nlp = spacy.load("el_core_news_lg")
    except Exception:
        try:
            nlp = spacy.load("el_core_news_md")
        except Exception:
            try:
                nlp = spacy.load("el_core_news_sm")
            except OSError:
                # Avoid shadowing the global 'spacy' by using spacy_cli here
                spacy_cli.download("el_core_news_sm")
                nlp = spacy.load("el_core_news_sm")
    # Allow very long parliamentary sessions
    nlp.max_length = max(12_000_000, nlp.max_length)

    # Add TextDescriptives components if available and requested
    if td is not None and INCLUDE_TD != "none":
        try:
            if INCLUDE_TD == "full":
                if "textdescriptives/all" not in nlp.pipe_names:
                    nlp.add_pipe("textdescriptives/all")
            else:  # minimal
                if "textdescriptives/dependency_distance" not in nlp.pipe_names:
                    nlp.add_pipe("textdescriptives/dependency_distance")
        except Exception:
            # Ignore TD failures silently
            pass

    return nlp


def load_stopwords_from_file(filepath: Optional[str]) -> set:
    """Load stopwords from a file with one word per line; fallback to a minimal Greek list."""
    if not filepath:
        return {"ο", "η", "το", "οι", "τα", "του", "της", "των", "τον", "την", "και"}
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            words = [ln.strip() for ln in f if ln.strip()]
        return set(words)
    except Exception:
        return {"ο", "η", "το", "οι", "τα", "του", "της", "των", "τον", "την", "και"}


def detect_polytonic_ratio(text: str) -> float:
    """Estimate share of polytonic-specific characters to decide if conversion is needed."""
    polytonic_chars = set(
        "ᾶᾷᾴᾳᾲἁἀἂἃἄἅἆἇἈἉἊἋἌἍἎἏἑἐἔἕἘἙἜἝἠἡἢἣἤἥἦἧἨἩἪἫἬἭἮἯἰἱἲἳἴἵἶἷἸἹἺἻἼἽἾἿὀὁὂὃὄὅὈὉὊὋὌὍὐὑὔὕὖὗὙὛὝὟὠὡὢὣὤὥὦὧὨὩὪὫὬὭὮὯῃῄῇῄῴῷῲῴῷῴῷῴῷᾠᾡᾢᾣᾤᾥᾦᾧῥῤ·"
    )
    meaningful = [c for c in text if not c.isspace()]
    if not meaningful:
        return 0.0
    count = sum(1 for c in meaningful if c in polytonic_chars)
    return count / len(meaningful)


def normalize_for_nlp(text: str, polytonic_mode: str = "auto") -> Tuple[str, Dict[str, float]]:
    """
    Normalize text for NLP processing.
    - If polytonic is detected and converter is available, convert to monotonic.
    - polytonic_mode: one of {auto, convert, none}
    Returns normalized_text and diagnostics.
    """
    diag = {}
    ratio = detect_polytonic_ratio(text)
    diag["polytonic_ratio"] = ratio

    should_convert = False
    if polytonic_mode == "convert":
        should_convert = True
    elif polytonic_mode == "auto":
        should_convert = ratio >= 0.01  # very small threshold; katharevousa often mixes
    else:  # "none"
        should_convert = False

    if should_convert and convert_polytonic_to_monotonic is not None:
        return convert_polytonic_to_monotonic(text), diag
    return text, diag


def count_greek_syllables(word: str) -> int:
    """Count syllables in a Greek word using vowel/diphthong heuristics."""
    word = word.lower()
    vowels = "αεηιουωάέήίόύώϊϋΐΰ"
    diphthongs = ["αι", "ει", "οι", "υι", "αυ", "ευ", "ηυ", "ου"]
    count = 0
    i = 0
    while i < len(word):
        if i < len(word) - 1 and word[i:i + 2] in diphthongs:
            count += 1
            i += 2
            continue
        if word[i] in vowels:
            count += 1
        i += 1
    return max(1, count)


KATHAREVOUSA_PATTERNS: Dict[str, re.Pattern] = {
    # Lexemes and function words typical of katharevousa/puristic usage
    "ostis": re.compile(r"\bὅστις|ὅστιν|ο[\u0301]?στις\b", re.IGNORECASE),
    "eis_prep": re.compile(r"\bεἰς\b|\bεις\b", re.IGNORECASE),
    "oun": re.compile(r"\bοὖν\b|\bουν\b", re.IGNORECASE),
    # διό and διότι are tracked as separate counters so the composite
    # kv_index averages the same fourteen surface markers reported in
    # Table 1 of the manuscript (one counter per marker).
    "dio": re.compile(r"\bδιό\b", re.IGNORECASE),
    "dioti": re.compile(r"\bδιότι\b", re.IGNORECASE),
    "dia": re.compile(r"\bδιά\b|\bδια\b", re.IGNORECASE),
    "uper": re.compile(r"\bὑπέρ\b|\bυπέρ\b", re.IGNORECASE),
    "ek": re.compile(r"\bἐκ\b|\bεκ\b", re.IGNORECASE),
    "pros": re.compile(r"\bπρός\b|\bπρος\b", re.IGNORECASE),
    # Morphological endings indicative of archaic register
    "ousi": re.compile(r"[αεηιουω][^\s]{0,4}ουσι(ν)?\b", re.IGNORECASE),
    "nai_inf": re.compile(r"\b[^\s]{2,}ναι\b", re.IGNORECASE),
    "theis_part": re.compile(r"\b[^\s]{2,}θείς\b|\b[^\s]{2,}θείσα\b|\b[^\s]{2,}θέν\b", re.IGNORECASE),
    "wn_part": re.compile(r"\b[^\s]{2,}ων\b|\b[^\s]{2,}ουσα\b|\b[^\s]{2,}ον\b", re.IGNORECASE),
    "archaic_neg_ou": re.compile(r"\bο?υχ?\b", re.IGNORECASE),  # ου, ουκ, ουχ
}


def katharevousa_markers(text: str, tokens: List[str]) -> Dict[str, float]:
    """Compute katharevousa marker rates and an overall index."""
    n_tokens = max(1, len(tokens))
    counts = {name: len(pattern.findall(text)) for name, pattern in KATHAREVOUSA_PATTERNS.items()}

    # Simple ou vs den ratio
    ou_count = len(re.findall(r"\bο?υχ?\b", text, flags=re.IGNORECASE))
    den_count = len(re.findall(r"\bδεν\b", text, flags=re.IGNORECASE))
    ou_den_ratio = ou_count / max(1, den_count)

    rates = {f"kv_{k}": v / n_tokens for k, v in counts.items()}
    rates["kv_ou_den_ratio"] = ou_den_ratio
    # Composite index: mean of rates scaled
    composite = sum(rates[k] for k in rates if k != "kv_ou_den_ratio") / max(1, (len(rates) - 1))
    rates["kv_index"] = composite
    return rates


def compute_metrics(doc: "spacy.tokens.Doc", raw_text: str, stop_words: set) -> Dict[str, float]:
    """Compute a comprehensive set of stylometric/linguistic metrics for a spaCy doc."""
    # Tokens excluding punctuation
    tokens = [t.text for t in doc if not t.is_punct]
    if not tokens:
        return {"error": "Empty or invalid text"}

    # Use a simple regex tokenizer for lengths and syllables
    word_like = re.findall(r"\w+", raw_text, flags=re.UNICODE)
    n_tokens = len(word_like)
    if n_tokens == 0:
        return {"error": "No word-like tokens"}

    # Sentences (fallback to 1 if segmenter struggles)
    n_sentences = max(1, sum(1 for _ in doc.sents))

    lemmas = [t.lemma_ for t in doc if not t.is_punct]
    unique_words = set(word_like)
    n_unique = len(unique_words)

    syllable_counts = [count_greek_syllables(w) for w in word_like]
    n_syll = sum(syllable_counts)
    avg_syll = n_syll / n_tokens

    # Frequency/entropy
    freq: Dict[str, int] = {}
    for w in word_like:
        freq[w] = freq.get(w, 0) + 1
    text_entropy = -sum((c / n_tokens) * math.log2(c / n_tokens) for c in freq.values())

    avg_sent_len = n_tokens / n_sentences
    avg_word_len = sum(len(w) for w in word_like) / n_tokens

    n_stop = sum(1 for w in tokens if w.lower() in stop_words)
    stop_ratio = (n_stop * 100) / n_tokens
    content_ratio = 100 - stop_ratio
    func_density = content_ratio / stop_ratio if stop_ratio > 0 else float("inf")
    avg_stop_per_sent = n_stop / n_sentences

    n_polysyll = sum(1 for c in syllable_counts if c > 3)
    n_monosyll = sum(1 for c in syllable_counts if c == 1)

    n_caps = sum(1 for w in word_like if w and w[0].isupper())

    punct_counts = {
        "fullstops": raw_text.count("."),
        "exclamation_marks": raw_text.count("!"),
        "question_marks": raw_text.count(";"),  # Greek question mark
        "commas": raw_text.count(","),
        "colons": raw_text.count(":"),
        "semicolons": raw_text.count("·"),  # ano teleia
        "dashes": raw_text.count("-"),
        "apostrophes": raw_text.count("'"),
        "quotation_marks": raw_text.count('"') + raw_text.count("«") + raw_text.count("»"),
        "parentheses": raw_text.count("(") + raw_text.count(")"),
    }
    punct_rates = {k: (v * 100) / n_tokens for k, v in punct_counts.items()}

    stats: Dict[str, float] = {
        "n_tokens": n_tokens,
        "n_sentences": n_sentences,
        "n_syll": n_syll,
        "avg_syll": avg_syll,
        "text_entropy": text_entropy,
        "n_unique_words": n_unique,
        "hapax_legomena": (sum(1 for c in freq.values() if c == 1) * 100) / n_unique if n_unique > 0 else 0,
        "unique_words_per_syllable": n_unique / n_syll if n_syll > 0 else 0,
        "avg_sentence_length": avg_sent_len,
        "avg_word_length": avg_word_len,
        "n_stopwords": stop_ratio,
        "n_content_words": content_ratio,
        "functional_density": func_density,
        "avg_stopwords_per_sentence": avg_stop_per_sent,
        "n_polysyllabic_words": (n_polysyll * 100) / n_tokens,
        "n_monosyllabic_words": (n_monosyll * 100) / n_tokens,
        "n_capitalized_words": (n_caps * 100) / n_tokens,
    }
    stats.update(punct_rates)

    # Dependency statistics
    try:
        dep_types: Dict[str, int] = {}
        distances: List[int] = []
        for tok in doc:
            if tok.dep_:
                dep_types[tok.dep_] = dep_types.get(tok.dep_, 0) + 1
            if tok.head is not tok:
                distances.append(abs(tok.i - tok.head.i))

        for dep, c in dep_types.items():
            stats[f"dep_rel_{dep}"] = (c * 100) / n_tokens

        if distances:
            mean_dep = sum(distances) / len(distances)
            stats["max_dependency_distance"] = max(distances)
            stats["dep_distances_variance"] = sum((d - mean_dep) ** 2 for d in distances) / len(distances)
        else:
            mean_dep = 0
    except Exception:
        mean_dep = 0

    # Lexical diversity
    try:
        # To avoid extremely long runtimes on very long texts, cap lexical diversity computations
        lemmas_for_ld = lemmas if len(lemmas) <= MAX_TOKENS_FOR_LD else lemmas[:MAX_TOKENS_FOR_LD]
        lex_div = {
            "TTR": ld.ttr(lemmas_for_ld),
            "Root_TTR": ld.root_ttr(lemmas_for_ld),
            "Log_TTR": ld.log_ttr(lemmas_for_ld),
            "Mass_TTR": ld.maas_ttr(lemmas_for_ld),
            "MSTTR": ld.msttr(lemmas_for_ld),
            "MATTR": ld.mattr(lemmas_for_ld),
            "HDD": ld.hdd(lemmas_for_ld),
            "MTLD": ld.mtld(lemmas_for_ld),
        }
        # Heavy sliding/bidirectional variants are optional and can be very slow
        if len(lemmas_for_ld) <= MAX_TOKENS_FOR_LD // 2:
            try:
                lex_div["MTLD_ma"] = ld.mtld_ma_wrap(lemmas_for_ld)
                lex_div["MTLD_ma_bi"] = ld.mtld_ma_bid(lemmas_for_ld)
            except Exception:
                pass
        stats.update({f"L_{k}": v for k, v in lex_div.items()})
    except Exception:
        pass

    # TextDescriptives metrics (prefixed with td_)
    if td is not None and INCLUDE_TD != "none":
        try:
            # Some TD components (e.g., coherence) require vectors; use safe mode
            include = None if INCLUDE_TD == "full" else ["dependency_distance", "descriptives", "readability"]
            td_df = td.extract_df(doc, include_text=False, modules=include)
            if not td_df.empty:
                td_metrics = td_df.iloc[0].to_dict()
                excluded = {
                    "dependency_distance_mean",
                    "dependency_distance_std",
                    "prop_adjacent_dependency_relation_mean",
                    "prop_adjacent_dependency_relation_std",
                }
                td_metrics = {k: v for k, v in td_metrics.items() if (v is not None and k not in excluded)}
                stats.update({f"td_{k}": v for k, v in td_metrics.items()})
        except Exception:
            pass

    # POS/NER distributions
    try:
        pos_counts: Dict[str, int] = {}
        for tok in doc:
            pos_counts[tok.pos_] = pos_counts.get(tok.pos_, 0) + 1
        for pos, c in pos_counts.items():
            stats[f"pos_{pos}"] = (c * 100) / n_tokens
    except Exception:
        pass

    try:
        ent_counts: Dict[str, int] = {}
        for ent in doc.ents:
            ent_counts[ent.label_] = ent_counts.get(ent.label_, 0) + 1
        for label, c in ent_counts.items():
            stats[f"NER_{label}"] = (c * 100) / n_tokens
    except Exception:
        pass

    # Case/Tense/Aspect/Mood and clause complexity (UD features)
    try:
        # Case distribution
        case_counts: Dict[str, int] = {}
        for tok in doc:
            vals = tok.morph.get("Case")
            for v in vals:
                case_counts[v] = case_counts.get(v, 0) + 1
        for case, c in case_counts.items():
            stats[f"case_{case}"] = (c * 100) / n_tokens
        if case_counts:
            total = sum(case_counts.values())
            stats["case_entropy"] = -sum((c / total) * math.log2(c / total) for c in case_counts.values())
    except Exception:
        pass

    try:
        tense: Dict[str, int] = {}
        aspect: Dict[str, int] = {}
        mood: Dict[str, int] = {}
        verb_count = 0
        for tok in doc:
            if tok.pos_ == "VERB":
                verb_count += 1
                for v in tok.morph.get("Tense"):
                    tense[v] = tense.get(v, 0) + 1
                for v in tok.morph.get("Aspect"):
                    aspect[v] = aspect.get(v, 0) + 1
                for v in tok.morph.get("Mood"):
                    mood[v] = mood.get(v, 0) + 1
        for k, dct in [("tense", tense), ("aspect", aspect), ("mood", mood)]:
            for v, c in dct.items():
                stats[f"{k}_{v}"] = (c * 100) / max(1, verb_count)
        for name, dct in [("tense", tense), ("aspect", aspect), ("mood", mood)]:
            if dct:
                total = sum(dct.values())
                stats[f"{name}_entropy"] = -sum((c / total) * math.log2(c / total) for c in dct.values())
            else:
                stats[f"{name}_entropy"] = 0
    except Exception:
        pass

    try:
        # Subordination/co-ordination proxies
        subordinate = {"csubj", "ccomp", "xcomp", "advcl", "acl", "acl:relcl"}
        sub_count = sum(1 for tok in doc if tok.dep_ in subordinate)
        coord_count = sum(1 for tok in doc if tok.dep_ == "cc")
        stats["subordinate_clauses"] = sub_count
        stats["subordinate_clauses_per_sentence"] = sub_count / n_sentences
        stats["coordination_count"] = coord_count
        stats["coordination_per_sentence"] = coord_count / n_sentences
        stats["clause_complexity_index"] = (sub_count + coord_count) / n_sentences
    except Exception:
        pass

    try:
        # Morphological richness
        lemma_forms: Dict[str, set] = {}
        for tok in doc:
            lemma = tok.lemma_
            form = tok.text.lower()
            if not lemma:
                continue
            if lemma not in lemma_forms:
                lemma_forms[lemma] = set()
            lemma_forms[lemma].add(form)
        inflection_counts = [len(v) for v in lemma_forms.values()]
        if inflection_counts:
            stats["avg_inflections_per_lemma"] = sum(inflection_counts) / len(inflection_counts)
            stats["max_inflections_per_lemma"] = max(inflection_counts)
            total_inflections = sum(inflection_counts)
            stats["inflection_entropy"] = -sum(
                (c / total_inflections) * math.log2(c / total_inflections) for c in inflection_counts if c > 0
            )
        else:
            stats["avg_inflections_per_lemma"] = 0
            stats["max_inflections_per_lemma"] = 0
            stats["inflection_entropy"] = 0
    except Exception:
        pass

    # Information density proxies
    try:
        adv = sum(1 for t in doc if t.pos_ == "ADV")
        noun = sum(1 for t in doc if t.pos_ == "NOUN")
        verb = sum(1 for t in doc if t.pos_ == "VERB")
        adj = sum(1 for t in doc if t.pos_ == "ADJ")
        content = adv + noun + verb + adj
        function = n_tokens - content
        stats["noun_verb_ratio"] = noun / max(1, verb)
        stats["content_function_ratio"] = content / max(1, function)
        stats["lexical_density"] = content / n_tokens
    except Exception:
        pass

    # Composite complexity
    try:
        factors = [
            stats.get("avg_sentence_length", 0),
            stats.get("avg_word_length", 0),
            mean_dep,
            stats.get("clause_complexity_index", 0),
            stats.get("avg_inflections_per_lemma", 0),
        ]
        valid = [f for f in factors if f > 0]
        stats["composite_complexity_index"] = sum(valid) / len(valid) if valid else 0
    except Exception:
        pass

    # Katharevousa markers
    try:
        kv = katharevousa_markers(raw_text, word_like)
        stats.update(kv)
    except Exception:
        pass

    return stats


def _sample_sentences_for_sentiment(doc: "spacy.tokens.Doc", max_sentences: int, max_chars: int) -> List[str]:
    sentences = [s.text.strip() for s in doc.sents if s.text and s.text.strip()]
    if not sentences:
        return []

    # Uniformly sample up to max_sentences across the document
    if len(sentences) > max_sentences:
        step = max(1, len(sentences) // max_sentences)
        sampled = sentences[::step][:max_sentences]
    else:
        sampled = sentences

    # Enforce character cap while preserving order
    total = 0
    capped: List[str] = []
    for s in sampled:
        if total + len(s) > max_chars:
            break
        capped.append(s)
        total += len(s)
    return capped


def _get_openai_client() -> Optional[object]:
    if OpenAI is None:
        return None
    api_key = (HARDCODED_OPENAI_API_KEY or os.environ.get("OPENAI_API_KEY", "")).strip()
    if not api_key:
        return None
    # Ensure the SDK reads the key via standard config
    try:
        os.environ["OPENAI_API_KEY"] = api_key
    except Exception:
        pass
    try:
        # Prefer default constructor for widest SDK compatibility
        return OpenAI()
    except Exception:
        # Fallback attempt in case passing api_key is supported in the installed SDK
        try:
            return OpenAI(api_key=api_key)  # type: ignore[arg-type]
        except Exception:
            return None


def analyze_sentiment_openai(sentences: List[str]) -> Dict[str, float]:
    """Call OpenAI once with multiple sentences and return aggregated sentiment metrics.

    Returns keys:
    - sent_label: str in {positive, neutral, negative, mixed}
    - sent_score: float in [-1, 1]
    - sent_pos_prob, sent_neu_prob, sent_neg_prob: floats in [0, 1]
    - sent_confidence: float in [0, 1]
    - sent_emotion_{emo}: floats in [0, 1] for a fixed set of emotions
    """
    global _SENTIMENT_WARNED

    # Resolve API key and backend
    api_key = (HARDCODED_OPENAI_API_KEY or os.environ.get("OPENAI_API_KEY", "")).strip()
    if not api_key:
        if not _SENTIMENT_WARNED:
            print("[Sentiment] OpenAI API key missing. Set HARDCODED_OPENAI_API_KEY or OPENAI_API_KEY.")
            _SENTIMENT_WARNED = True
        return {}

    # Ensure environment variable for both SDKs
    try:
        os.environ["OPENAI_API_KEY"] = api_key
    except Exception:
        pass

    backend_mode = None
    backend_obj = None
    if _OPENAI_HAS_V1:
        try:
            backend_obj = OpenAI()
            backend_mode = "v1"
        except Exception:
            backend_obj = None
            backend_mode = None
    if backend_mode is None and _OPENAI_HAS_V0:
        try:
            openai_legacy.api_key = api_key
            backend_obj = openai_legacy
            backend_mode = "v0"
        except Exception:
            backend_obj = None
            backend_mode = None

    if backend_mode is None or backend_obj is None:
        if not _SENTIMENT_WARNED:
            print("[Sentiment] OpenAI client not available (install/upgrade 'openai' package). Skipping sentiment.")
            _SENTIMENT_WARNED = True
        return {}

    if not sentences:
        return {}

    # Build a compact prompt
    labeled = [f"S{i+1}: {s}" for i, s in enumerate(sentences)]
    joined_text = "\n".join(labeled)
    user_prompt = (
        "You are a multilingual sentiment analysis engine with expertise in Greek. "
        "Given a set of sentences (S1..Sn) from the same document, infer the OVERALL sentiment of the document. "
        "Output ONLY a compact JSON object matching this schema and nothing else:\n"
        "{\n"
        "  \"label\": one of [\"positive\", \"neutral\", \"negative\", \"mixed\"],\n"
        "  \"score\": number between -1 (very negative) and 1 (very positive),\n"
        "  \"probabilities\": { \"positive\": number, \"neutral\": number, \"negative\": number },\n"
        "  \"emotions\": { \"joy\": number, \"sadness\": number, \"anger\": number, \"fear\": number, \"disgust\": number, \"surprise\": number, \"trust\": number, \"anticipation\": number },\n"
        "  \"confidence\": number between 0 and 1\n"
        "}\n"
        "The sentences are:\n" + joined_text
    )

    # Try multiple models for robustness
    fallback_models = []
    try:
        fallback_models.append(OPENAI_MODEL)
    except Exception:
        pass
    for m in ["gpt-4o-mini", "gpt-4o", "gpt-3.5-turbo-0125"]:
        if m not in fallback_models:
            fallback_models.append(m)

    last_err: Optional[Exception] = None
    for model_name in fallback_models:
        try:
            # Use chat.completions to ensure broad compatibility
            if backend_mode == "v1":
                resp = backend_obj.chat.completions.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": "You analyze sentiment and return strict JSON only."},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.0,
                    max_tokens=300,
                    timeout=45,
                )
                content = resp.choices[0].message.content if resp and resp.choices else ""
            else:
                # legacy 0.x SDK
                resp = backend_obj.ChatCompletion.create(
                    model=model_name,
                    messages=[
                        {"role": "system", "content": "You analyze sentiment and return strict JSON only."},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.0,
                    max_tokens=300,
                    request_timeout=45,
                )
                content = resp["choices"][0]["message"]["content"] if resp and resp.get("choices") else ""
            # Extract JSON
            text = content.strip()
            # Try to locate a JSON object
            start = text.find("{")
            end = text.rfind("}")
            if start != -1 and end != -1 and end > start:
                text = text[start:end+1]
            data = json.loads(text)

            label = str(data.get("label", "")).lower()
            if label not in {"positive", "neutral", "negative", "mixed"}:
                label = ""

            probs = data.get("probabilities", {}) or {}
            emotions = data.get("emotions", {}) or {}
            result = {
                "sent_label": label,
                "sent_score": float(data.get("score", 0.0) or 0.0),
                "sent_pos_prob": float(probs.get("positive", 0.0) or 0.0),
                "sent_neu_prob": float(probs.get("neutral", 0.0) or 0.0),
                "sent_neg_prob": float(probs.get("negative", 0.0) or 0.0),
                "sent_confidence": float(data.get("confidence", 0.0) or 0.0),
            }
            # Standardize emotion keys
            for emo in ["joy", "sadness", "anger", "fear", "disgust", "surprise", "trust", "anticipation"]:
                val = emotions.get(emo, 0.0)
                try:
                    result[f"sent_emotion_{emo}"] = float(val or 0.0)
                except Exception:
                    result[f"sent_emotion_{emo}"] = 0.0
            return result
        except Exception as e:
            last_err = e
            continue
    if last_err and not _SENTIMENT_WARNED:
        print(f"[Sentiment] OpenAI call failed across models: {last_err}")
        _SENTIMENT_WARNED = True
    return {}


def extract_year_from_name(filename: str) -> Optional[int]:
    """Find a 4-digit year in the filename/path."""
    match = re.search(r"(19\d{2}|20\d{2})", filename)
    if match:
        return int(match.group(1))
    return None


def process_text_item(
    text_id: str,
    raw_text: str,
    nlp: "spacy.Language",
    stop_words: set,
    polytonic_mode: str = "auto",
    year: Optional[int] = None,
) -> Optional[Dict[str, float]]:
    """Process a single text item and return metrics, or None if processing fails."""
    # Skip extremely short texts
    if len(raw_text.strip()) < 10:
        print(f"Skipping {text_id}: too short")
        return None

    norm_text, diag = normalize_for_nlp(raw_text, polytonic_mode=polytonic_mode)

    try:
        doc = nlp(norm_text)
        stats = compute_metrics(doc, raw_text=raw_text, stop_words=stop_words)
        
        # Sentiment analysis (optional)
        if ENABLE_SENTIMENT and SENTIMENT_PROVIDER == "openai":
            try:
                sampled = _sample_sentences_for_sentiment(
                    doc, MAX_SENTIMENT_SENTENCES, MAX_SENTIMENT_CHARS
                )
                sent = analyze_sentiment_openai(sampled)
                if sent:
                    stats.update(sent)
            except Exception:
                pass
        # Ensure sentiment default fields exist regardless of API outcome/provider
        _ensure_sentiment_defaults(stats)
                
        if isinstance(stats, dict) and "error" not in stats:
            stats["text_id"] = text_id
            stats["polytonic_ratio"] = diag.get("polytonic_ratio", 0.0)
            
            # Use provided year or try to extract from text_id
            if year is not None:
                final_year = year
            else:
                final_year = extract_year_from_name(text_id)
                if final_year is None:
                    final_year = 0  # Default when no year can be extracted
                    
            stats["year"] = final_year
            stats["decade"] = (final_year // 10) * 10 if final_year else 0
            return stats
        else:
            print(f"Skipping {text_id}: {stats.get('error', 'Unknown error')}")
            return None
    except Exception as e:
        print(f"Error processing {text_id}: {e}")
        return None


def process_folder(
    folder_path: str,
    stopwords_path: Optional[str],
    polytonic_mode: str = "auto",
) -> pd.DataFrame:
    """Process all .txt files in folder (non-recursive) and return a DataFrame of metrics."""
    stop_words = load_stopwords_from_file(stopwords_path)
    nlp = try_load_spacy_el()

    results: List[Dict[str, float]] = []
    files = [f for f in os.listdir(folder_path) if f.lower().endswith(".txt")]
    files.sort()

    for fi, fname in enumerate(files, 1):
        print(f"[{fi}/{len(files)}] Processing: {fname}", flush=True)
        fpath = os.path.join(folder_path, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as fh:
                raw = fh.read()
        except Exception:
            # Try fallback encoding
            with open(fpath, "r", encoding="utf-16", errors="ignore") as fh:
                raw = fh.read()

        stats = process_text_item(fname, raw, nlp, stop_words, polytonic_mode)
        if stats:
            # For file processing, use filename as text_file and add file metadata
            stats["text_file"] = fname
            # Try to get year from file metadata if not found in filename
            if stats["year"] == 0:
                try:
                    ts = os.path.getmtime(fpath)
                    year = datetime.fromtimestamp(ts).year
                    stats["year"] = year
                    stats["decade"] = (year // 10) * 10
                except Exception:
                    pass
            results.append(stats)

    if not results:
        return pd.DataFrame(columns=["text_file"])  # empty

    df = pd.DataFrame(results)
    # Ensure first columns order for file processing
    cols = df.columns.tolist()
    for key in ["text_file", "text_id", "year", "decade"]:
        if key in cols:
            cols.insert(0, cols.pop(cols.index(key)))
    df = df[cols]
    df = df.fillna(0)
    return df


def process_excel(
    excel_path: str,
    text_column: str,
    id_column: Optional[str],
    year_column: Optional[str],
    stopwords_path: Optional[str],
    polytonic_mode: str = "auto",
) -> pd.DataFrame:
    """Process texts from an Excel file and return a DataFrame of metrics."""
    try:
        # Read the Excel file
        df_input = pd.read_excel(excel_path)
        print(f"Loaded Excel file with {len(df_input)} rows and columns: {list(df_input.columns)}")
    except Exception as e:
        print(f"Error reading Excel file {excel_path}: {e}")
        return pd.DataFrame(columns=["text_id"])

    # Validate text column exists
    if text_column not in df_input.columns:
        available_cols = list(df_input.columns)
        print(f"Error: Text column '{text_column}' not found. Available columns: {available_cols}")
        return pd.DataFrame(columns=["text_id"])

    # Determine ID column
    if id_column and id_column in df_input.columns:
        id_source = id_column
    else:
        if id_column:
            print(f"Warning: ID column '{id_column}' not found. Using row index as ID.")
        id_source = None

    # Determine year column
    if year_column and year_column in df_input.columns:
        year_source = year_column
        print(f"Using year column: {year_column}")
    else:
        if year_column:
            print(f"Warning: Year column '{year_column}' not found. Will try to extract from ID or use default.")
        year_source = None

    stop_words = load_stopwords_from_file(stopwords_path)
    nlp = try_load_spacy_el()

    results: List[Dict[str, float]] = []
    
    for idx, row in df_input.iterrows():
        # Get text content
        text_content = row[text_column]
        if pd.isna(text_content) or not isinstance(text_content, str):
            print(f"Skipping row {idx}: empty or invalid text")
            continue

        # Get text ID
        if id_source:
            text_id = str(row[id_source])
        else:
            text_id = f"row_{idx}"

        # Get year if available
        year_value = None
        if year_source:
            try:
                year_raw = row[year_source]
                if not pd.isna(year_raw):
                    year_value = int(year_raw)
            except (ValueError, TypeError):
                print(f"Warning: Invalid year value '{year_raw}' in row {idx}, column '{year_source}'")

        stats = process_text_item(text_id, text_content, nlp, stop_words, polytonic_mode, year=year_value)
        if stats:
            results.append(stats)

    if not results:
        return pd.DataFrame(columns=["text_id"])  # empty

    df = pd.DataFrame(results)
    # Ensure first columns order for Excel processing
    cols = df.columns.tolist()
    for key in ["text_id", "year", "decade"]:
        if key in cols:
            cols.insert(0, cols.pop(cols.index(key)))
    df = df[cols]
    df = df.fillna(0)
    return df


def aggregate_diachronic(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return aggregates by year and by decade for numeric columns."""
    if df.empty:
        return df, df
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    # Exclude year/decade from mean-of-means weirdness for clarity
    for ex in ["year", "decade"]:
        if ex in numeric_cols:
            numeric_cols.remove(ex)

    by_year = df.groupby("year")[numeric_cols].mean().reset_index().sort_values("year") if "year" in df.columns else pd.DataFrame()
    by_decade = df.groupby("decade")[numeric_cols].mean().reset_index().sort_values("decade") if "decade" in df.columns else pd.DataFrame()
    return by_year, by_decade


def write_excel(out_path: str, df_docs: pd.DataFrame, df_year: pd.DataFrame, df_decade: pd.DataFrame) -> str:
    """Write multiple sheets to an Excel workbook with engine fallback and lock-safe behavior.

    Returns the actual path used to write the file.
    """
    def _write(path: str, engine: str) -> None:
        with pd.ExcelWriter(path, engine=engine) as writer:
            df_docs.to_excel(writer, index=False, sheet_name="docs")
            if not df_year.empty:
                df_year.to_excel(writer, index=False, sheet_name="by_year")
            if not df_decade.empty:
                df_decade.to_excel(writer, index=False, sheet_name="by_decade")

            # Minimal readme sheet
            readme = pd.DataFrame({
                "key": [
                    "INPUT_MODE",
                    "text_file/text_id",
                    "year",
                    "decade",
                    "kv_index",
                    "polytonic_ratio",
                    "INCLUDE_TD",
                    "MAX_TOKENS_FOR_LD",
                    "ENABLE_SENTIMENT",
                    "SENTIMENT_PROVIDER",
                    "OPENAI_MODEL",
                    "note",
                ],
                "description": [
                    f"Input mode used: {INPUT_MODE}",
                    "Filename (folder mode) or text identifier (Excel mode)",
                    "Detected year (from filename/ID or mtime for files)",
                    "Floor(year/10)*10",
                    "Composite katharevousa marker index (higher = more katharevousa)",
                    "Share of polytonic-specific characters in raw text",
                    f"TextDescriptives mode used: {INCLUDE_TD}",
                    f"LD cap: {MAX_TOKENS_FOR_LD}",
                    f"Whether sentiment analysis ran (requires OPENAI_API_KEY)",
                    f"Provider for sentiment analysis (currently 'openai')",
                    f"OpenAI model used for sentiment: {OPENAI_MODEL}",
                    "spaCy el_core_news_* with optional polytonic→monotonic normalization",
                ],
            })
            readme.to_excel(writer, index=False, sheet_name="README")

    last_err: Optional[Exception] = None
    # Primary attempt
    for engine in ("xlsxwriter", "openpyxl"):
        try:
            _write(out_path, engine)
            return out_path
        except ModuleNotFoundError as e:
            last_err = e
            continue
        except PermissionError:
            # File is likely open/locked (e.g., Excel keeping it busy). Write to an alternate path with timestamp.
            base, ext = os.path.splitext(out_path)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            alt_path = f"{base}_{ts}{ext}"
            print(f"Target Excel is locked. Writing to alternate file: {alt_path}")
            # Try both engines for the alternate path
            alt_last_err: Optional[Exception] = None
            for eng2 in ("xlsxwriter", "openpyxl"):
                try:
                    _write(alt_path, eng2)
                    return alt_path
                except ModuleNotFoundError as e2:
                    alt_last_err = e2
                    continue
            if alt_last_err:
                raise alt_last_err
            raise
        except Exception as e:
            last_err = e
            continue

    # If all attempts failed, raise the last error
    if last_err:
        raise last_err
    # Fallback (should not reach)
    raise RuntimeError("Failed to write Excel file for unknown reasons")


def main():
    # Resolve stopwords path: treat empty string as None
    sw_path = STOPWORDS_PATH if STOPWORDS_PATH.strip() else None

    print(f"Processing Greek texts using mode: {INPUT_MODE}")
    
    # Process based on input mode
    if INPUT_MODE.lower() == "excel":
        print(f"Reading from Excel file: {INPUT_EXCEL}")
        print(f"Text column: {TEXT_COLUMN}")
        if ID_COLUMN.strip():
            print(f"ID column: {ID_COLUMN}")
        else:
            print("ID column: (using row index)")
        if YEAR_COLUMN.strip():
            print(f"Year column: {YEAR_COLUMN}")
        else:
            print("Year column: (trying to extract from ID or using default)")
        
        df_docs = process_excel(
            excel_path=INPUT_EXCEL,
            text_column=TEXT_COLUMN,
            id_column=ID_COLUMN.strip() if ID_COLUMN.strip() else None,
            year_column=YEAR_COLUMN.strip() if YEAR_COLUMN.strip() else None,
            stopwords_path=sw_path,
            polytonic_mode=POLYTONIC_MODE
        )
    elif INPUT_MODE.lower() == "folder":
        print(f"Reading from folder: {INPUT_DIR}")
        df_docs = process_folder(INPUT_DIR, sw_path, polytonic_mode=POLYTONIC_MODE)
    else:
        print(f"Error: Invalid INPUT_MODE '{INPUT_MODE}'. Must be 'folder' or 'excel'.")
        return

    if df_docs.empty:
        print("No texts were successfully processed. Exiting.")
        return

    df_year, df_decade = aggregate_diachronic(df_docs)

    # Ensure parent dir exists
    out_dir = os.path.dirname(OUT_XLSX)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    saved_path = write_excel(OUT_XLSX, df_docs, df_year, df_decade)
    print(f"Saved results to {saved_path}")
    
    if INPUT_MODE.lower() == "excel":
        print(f"Processed {len(df_docs)} texts from Excel file.")
    else:
        print(f"Processed {len(df_docs)} files from folder.")


if __name__ == "__main__":
    main()


