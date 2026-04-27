# -*- coding: utf-8 -*-
"""
bertopic_greek_parliament_module.py

A module-style BERTopic pipeline for Greek parliamentary questions (Excel input),
designed to be *imported and run from an IDE* (no __main__ auto-execution).

Usage in an IDE (e.g., PyCharm, VS Code, Spyder, Jupyter):
----------------------------------------------------------
>>> from bertopic_greek_parliament_module import Config, run_pipeline, quickstart
>>> # Quick start with sane defaults (auto-detects a single .xlsx in the working dir)
>>> topic_model, df_assign, labels, info = quickstart()

Or with explicit configuration:
>>> cfg = Config(
...     excel_path="corpus.xlsx",          # or None to auto-detect
...     text_column="text",
...     party_column="party",
...     nr_topics="auto",                  # or an int (e.g., 30)
...     words_per_topic=10,
...     stopwords_path="stopwords.txt",    # or None for auto-detection
...     use_openai=True,                   # set True if you want LLM labels
...     openai_model="gpt-4o-mini",        # OpenAI model to use
...     openai_api_key="your-api-key"      # hardcoded OpenAI API key
... )
>>> topic_model, df_assign, labels, info = run_pipeline(cfg)

Outputs:
- CSVs in ./outputs/
- Static PNGs in ./outputs/figures/
- Interactive HTML in ./outputs/interactive/
- Saved BERTopic model in ./outputs/bertopic_model/
"""

import os
import re
import glob
import json
import math
import unicodedata
import warnings
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ---------- Safe import helper (you can remove if you prefer preinstalled deps) ----------
def _safe_import(pkg, pip_name=None):
    try:
        return __import__(pkg)
    except Exception:
        pip_name = pip_name or pkg
        print(f"[setup] Installing missing package: {pip_name} ...")
        import subprocess, sys
        subprocess.check_call([sys.executable, "-m", "pip", "install", pip_name])
        return __import__(pkg)

def _check_openai_version():
    """Check if OpenAI version is compatible with BERTopic."""
    try:
        import openai
        try:
            from packaging import version
        except ImportError:
            # Fallback to simple string comparison if packaging not available
            if hasattr(openai, '__version__'):
                version_str = openai.__version__
                if version_str.startswith('0.'):
                    print(f"[warning] OpenAI version {version_str} detected. BERTopic requires OpenAI >= 1.0.0")
                    print("[warning] Please upgrade with: pip install 'openai>=1.0.0'")
                    return False
                else:
                    print(f"[setup] OpenAI version {version_str} - likely compatible with BERTopic")
                    return True
            return True
        
        current_version = version.parse(openai.__version__)
        min_version = version.parse("1.0.0")
        
        if current_version < min_version:
            print(f"[warning] OpenAI version {openai.__version__} detected. BERTopic requires OpenAI >= 1.0.0")
            print("[warning] Please upgrade with: pip install 'openai>=1.0.0'")
            return False
        else:
            print(f"[setup] OpenAI version {openai.__version__} - compatible with BERTopic")
            return True
    except ImportError:
        print("[warning] OpenAI not installed. Some features may not work.")
        return False
    except Exception as e:
        print(f"[warning] Could not check OpenAI version: {e}")
        return True  # Assume it's OK to avoid blocking the script


# Core libs
bertopic = _safe_import("bertopic", "bertopic==0.16.4")
umap = _safe_import("umap")
hdbscan = _safe_import("hdbscan")
sentence_transformers = _safe_import("sentence_transformers", "sentence-transformers")
plotly = _safe_import("plotly")
matplotlib = _safe_import("matplotlib")
seaborn = _safe_import("seaborn")
_openpyxl = _safe_import("openpyxl")
try:
    _ = __import__("kaleido")
except Exception:
    _safe_import("kaleido")

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from bertopic import BERTopic
try:
    from bertopic.representation import OpenAI as BT_OpenAI
except Exception:
    BT_OpenAI = None
try:
    from bertopic.representation import KeyBERTInspired as BT_KeyBERT
except Exception:
    BT_KeyBERT = None

from matplotlib import pyplot as plt
import seaborn as sns


# ---------- Plot style (publication friendly) ----------
sns.set_theme(context="talk", style="whitegrid", font="DejaVu Sans")
plt.rcParams["figure.dpi"] = 140
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 12


# ---------- Config dataclass ----------
@dataclass
class Config:
    # Files
    excel_path: Optional[str] = r"data/Data.xlsx"        # If None: try 'corpus.xlsx', else auto-detect a single .xlsx in CWD
    text_column: str = "text"
    party_column: str = "party"
    stopwords_path: Optional[str] = r"data/stopwords.txt"    # If None: try ./stopwords.txt; else fallback list

    # Modeling
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
    nr_topics: Optional[str] = "auto"       # 'auto' or int-as-string
    words_per_topic: int = 10
    min_df: int = 2
    ngram_min: int = 1
    ngram_max: int = 2
    random_state: int = 42
    umap_n_components: int = 5
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.0
    umap_metric: str = "cosine"
    min_topic_size: int = 15

    # Labeling (LLM) - Use OpenAI to generate proper topic labels from topic words
    use_openai: bool = True                   # Enable OpenAI for intelligent topic labeling
    openai_model: str = "gpt-4o-mini"
    openai_api_key: str = ""  # set via OPENAI_API_KEY env var instead  # REPLACE with your actual OpenAI API key
    openai_label_prompt: str = (
        "Είσαι ειδικός στην πολιτική επιστήμη και ανάλυση κοινοβουλευτικού λόγου.\n"
        "Σου δίνεται μια λίστα σημαντικών όρων (λέξεις-κλειδιά) και σύντομες ενδεικτικές "
        "ερωτήσεις Βουλής στα ελληνικά για ένα θέμα.\n"
        "Παρήγαγε έναν ΣΥΝΤΟΜΟ τίτλο/επιγραφή θέματος στα ελληνικά (το πολύ 5 λέξεις) "
        "που συνοψίζει με ακαδημαϊκή ακρίβεια το πολιτικό/πολιτικής δημόσιας διοίκησης περιεχόμενο.\n"
        "- Απόφυγε αγγλικές λέξεις, hashtags ή εισαγωγικά.\n"
        "- Χρησιμοποίησε ορολογία πολιτικών πεδίων (π.χ. «Δημόσια Υγεία», «Αγροτική Πολιτική», «Ενέργεια & Περιβάλλον»).\n"
        "ΕΠΙΣΤΡΕΨΕ μόνο την επιγραφή χωρίς εξηγήσεις.\n"
    )

    # Party filtering - Add party names here to exclude them from analysis
    excluded_parties: List[str] = field(default_factory=lambda: [
        'nan', 'Unknown', 'NaN', 'unknown',  # Default exclusions
        'Κόμμα Σοσιαλιστικής Πρωτοβουλίας'   # Add any party names you want to filter
    ])
    
    # Outputs
    out_dir: Path = Path(r"outputs/topic_modeling")
    fig_dir: Path = Path(r"outputs/topic_modeling/figures")
    html_dir: Path = Path(r"outputs/topic_modeling/interactive")


# ---------- Utility functions ----------
def _ensure_dirs(cfg: Config):
    cfg.out_dir.mkdir(exist_ok=True)
    cfg.fig_dir.mkdir(parents=True, exist_ok=True)
    cfg.html_dir.mkdir(parents=True, exist_ok=True)


def _filter_parties(df: pd.DataFrame, party_col: str, cfg: Config) -> pd.DataFrame:
    """Filter out unwanted parties based on configuration."""
    original_len = len(df)
    
    # Filter out excluded parties
    df_filtered = df[~df[party_col].isin(cfg.excluded_parties)].copy()
    
    # Also filter out null values
    df_filtered = df_filtered[df_filtered[party_col].notna()].copy()
    
    filtered_len = len(df_filtered)
    removed_count = original_len - filtered_len
    
    if removed_count > 0:
        print(f"[filter] Removed {removed_count} documents from excluded parties: {cfg.excluded_parties}")
    
    return df_filtered


def _find_excel_file(cfg: Config) -> Path:
    if cfg.excel_path and Path(cfg.excel_path).exists():
        return Path(cfg.excel_path)
    default = Path("corpus.xlsx")
    if default.exists():
        return default
    candidates = [Path(p) for p in glob.glob("*.xlsx")]
    if len(candidates) == 1:
        return candidates[0]
    elif len(candidates) == 0:
        raise FileNotFoundError("No Excel file found. Put your corpus as 'corpus.xlsx' or set cfg.excel_path.")
    else:
        raise FileExistsError(f"Multiple .xlsx files found: {candidates}. Set cfg.excel_path to disambiguate.")


def _load_stopwords(cfg: Config) -> List[str]:
    """
    Load stopwords from file with robust error handling and fallback options.
    Priority order: 
    1. cfg.stopwords_path (if specified and exists)
    2. './stopwords.txt' in current directory
    3. Built-in fallback list
    """
    # Try configured stopwords path first
    if cfg.stopwords_path:
        stopwords_path = Path(cfg.stopwords_path)
        if stopwords_path.exists():
            try:
                print(f"[stopwords] Loading from configured path: {stopwords_path}")
                with open(stopwords_path, 'r', encoding='utf-8') as f:
                    stopwords = [w.strip() for w in f.read().splitlines() if w.strip()]
                # Add administrative/formal language stopwords
                admin_stopwords = _get_administrative_stopwords()
                stopwords.extend(admin_stopwords)
                stopwords = sorted(list(set(stopwords)))  # Remove duplicates
                print(f"[stopwords] Loaded {len(stopwords)} stopwords from {stopwords_path} (includes administrative terms)")
                return stopwords
            except Exception as e:
                print(f"[stopwords] Error reading {stopwords_path}: {e}")
                print("[stopwords] Trying fallback options...")
        else:
            print(f"[stopwords] Configured path not found: {stopwords_path}")
            print("[stopwords] Trying fallback options...")
    
    # Try local stopwords.txt
    local_path = Path("stopwords.txt")
    if local_path.exists():
        try:
            print(f"[stopwords] Loading from local file: {local_path}")
            with open(local_path, 'r', encoding='utf-8') as f:
                stopwords = [w.strip() for w in f.read().splitlines() if w.strip()]
            # Add administrative/formal language stopwords
            admin_stopwords = _get_administrative_stopwords()
            stopwords.extend(admin_stopwords)
            stopwords = sorted(list(set(stopwords)))  # Remove duplicates
            print(f"[stopwords] Loaded {len(stopwords)} stopwords from {local_path} (includes administrative terms)")
            return stopwords
        except Exception as e:
            print(f"[stopwords] Error reading {local_path}: {e}")
            print("[stopwords] Using built-in fallback list...")
    
    # Fallback to built-in Greek stopwords
    print("[stopwords] Using built-in Greek stopwords fallback list")
    fallback = set("""
    και να του της της το την των των των που για με στις στον στην στο στα ως από στον στην τους της τον τη
    στον στις στην των των είναι ήταν είχε έχουν έχει κατά προς χωρίς μεταξύ στις στους αυτές αυτή αυτό αυτά
    πως όπως αλλά όμως επίσης ακόμη ακόμα μόνο μόνη μόνος μόνες μόνοι τώρα εδώ εκεί πάνω κάτω μπροστά πίσω
    μέσα έξω δεξιά αριστερά μετά πριν σήμερα χθες αύριο πότε πού γιατί πώς τι ποιος ποια ποιο ποιες ποιοι
    """.split())
    stopwords = sorted([w.strip() for w in fallback if w.strip()])
    
    # Add administrative/formal language stopwords
    admin_stopwords = _get_administrative_stopwords()
    stopwords.extend(admin_stopwords)
    stopwords = sorted(list(set(stopwords)))  # Remove duplicates
    
    print(f"[stopwords] Using {len(stopwords)} built-in Greek stopwords (includes administrative terms)")
    return stopwords


def _get_administrative_stopwords() -> List[str]:
    """Get Greek parliamentary/administrative stopwords to focus on content."""
    return [
        # Formal titles and roles
        "υπουργον", "υπουργος", "υπουργου", "υπουργω", "υπουργε", "υπουργοι", "υπουργων",
        "προεδρον", "προεδρος", "προεδρου", "προεδρω", "προεδρε", "προεδρους", "προεδρων",
        "βουλευτης", "βουλευτου", "βουλευτων", "βουλευτες", "βουλευτας",
        "κυβερνησις", "κυβερνηση", "κυβερνησης", "κυβερνησεων",
        
        # Question/parliamentary procedure words
        "ερωταται", "ερωτησις", "ερωτηση", "ερωτησης", "ερωτησεων", "ερωτηματα", "ερωτηματος",
        "ερωτησεις", "ερωτημα", "ερωτηματων", "ερωτωμενος", "ερωτωμενου",
        "απαντησις", "απαντηση", "απαντησης", "απαντησεων", "απαντα", "απαντησε",
        
        # Parliamentary/official language
        "βουλης", "βουλη", "βουλην", "προεδρειο", "προεδρειου", "υπηρεσιων", "υπηρεσια",
        "συνεδριασις", "συνεδριαση", "συνεδριασης", "συνεδριασεων",
        "κοινοβουλιο", "κοινοβουλιου", "κοινοβουλευτικος", "κοινοβουλευτικη",
        "επισημως", "επισημος", "επισημη", "επισημο", "επισημου", "επισημης",
        
        # Ministry names (to focus on content, not addressee)
        "γεωργιας", "παιδειας", "μεταφορων", "υγειας", "οικονομιας", "οικονομικων",
        "εσωτερικων", "εξωτερικων", "δικαιοσυνης", "αναπτυξης", "περιβαλλοντος",
        "εργασιας", "κοινωνικων", "πολιτισμου", "τουρισμου", "ναυτιλιας",
        "εθνικης", "αμυνας", "δημοσιας", "ταξης", "προστασιας", "πολιτη",
        
        # Formal/procedural language
        "κυριος", "κυρια", "κυριου", "κυριας", "κυριων", "αξιοτιμος", "αξιοτιμη",
        "διοτι", "καθοτι", "επειδη", "δεδομενου", "λογω", "χαριν", "ενεκα",
        "συμφωνως", "κατ", "άρθρο", "αρθρου", "νομος", "νομου", "νομων",
        "διαταξις", "διαταξη", "διαταξης", "διαταξεων", "κανονισμος", "κανονισμου"
    ]


def _greek_normalize(s: str) -> str:
    s = str(s).lower().strip()
    s = "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")
    s = re.sub(r"[^a-zα-ωάέίήύόώϊϋΐΰ\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _build_vectorizer(cfg: Config, stopwords: List[str]) -> CountVectorizer:
    sw_norm = sorted({_greek_normalize(w) for w in stopwords if w})
    token_pattern = r"(?u)\b[α-ωa-z][α-ωa-z]+\b"
    return CountVectorizer(
        stop_words=sw_norm,
        ngram_range=(cfg.ngram_min, cfg.ngram_max),
        min_df=cfg.min_df,
        token_pattern=token_pattern,
        lowercase=False,
        strip_accents=None
    )


def _prepare_docs(df: pd.DataFrame, text_col: str) -> List[str]:
    if text_col not in df.columns:
        raise KeyError(f"text_column='{text_col}' not found in Excel columns: {list(df.columns)}")
    docs_raw = df[text_col].astype(str).fillna("").tolist()
    docs_norm = [_greek_normalize(t) for t in docs_raw]
    return docs_norm


def _get_representation(cfg: Config):
    """
    Configure topic representation model.
    
    Note: OpenAI representation is currently disabled due to a bug in BERTopic 0.16.4
    where truncate_document function has an UnboundLocalError. KeyBERT works well
    and provides good topic representations for Greek text.
    """
    if cfg.use_openai and BT_OpenAI is not None:
        print("[labeling] WARNING: OpenAI representation is currently disabled due to BERTopic library bug.")
        print("[labeling] The current BERTopic version has an issue with OpenAI's truncate_document function.")
        print("[labeling] Using KeyBERT representation instead, which works well for Greek text.")
        
        # Use hardcoded API key from config (for future when bug is fixed)
        api_key = cfg.openai_api_key
        if not api_key or api_key == "your-openai-api-key-here":
            print("[labeling] OpenAI API key not properly set in config. Falling back to KeyBERT labels.")
            print("[labeling] Please update cfg.openai_api_key with your actual OpenAI API key.")
        else:
            # Commenting out OpenAI initialization due to BERTopic bug
            # Will be re-enabled when BERTopic fixes the truncate_document issue
            print("[labeling] OpenAI API key detected but disabled due to library compatibility issue.")
            pass
    
    # Use KeyBERT representation (works reliably)
    if BT_KeyBERT is not None:
        print("[labeling] Using KeyBERT representation for topic labeling.")
        return BT_KeyBERT()
    return None


def _build_topic_model(cfg: Config, vectorizer: CountVectorizer) -> BERTopic:
    umap_model = umap.UMAP(
        n_neighbors=cfg.umap_n_neighbors,
        n_components=cfg.umap_n_components,
        min_dist=cfg.umap_min_dist,
        metric=cfg.umap_metric,
        random_state=cfg.random_state,
        verbose=False,
    )
    hdbscan_model = hdbscan.HDBSCAN(
        min_cluster_size=cfg.min_topic_size,
        metric="euclidean",
        cluster_selection_method="eom",
        prediction_data=True
    )
    embedding_model = sentence_transformers.SentenceTransformer(cfg.embedding_model)

    nr_topics = "auto"
    if isinstance(cfg.nr_topics, str) and cfg.nr_topics.isdigit():
        nr_topics = int(cfg.nr_topics)
    elif isinstance(cfg.nr_topics, str) and cfg.nr_topics.lower() != "auto":
        print(f"[config] Unrecognized nr_topics={cfg.nr_topics}, using 'auto'.")

    return BERTopic(
        embedding_model=embedding_model,
        umap_model=umap_model,
        hdbscan_model=hdbscan_model,
        vectorizer_model=vectorizer,
        representation_model=_get_representation(cfg),
        top_n_words=cfg.words_per_topic,
        nr_topics=nr_topics,
        language="multilingual",
        calculate_probabilities=True,
        verbose=True,
        low_memory=True,
        min_topic_size=cfg.min_topic_size,
    )


def _generate_openai_topic_labels(topic_model: BERTopic, cfg: Config) -> Dict[int, str]:
    """Use OpenAI to generate intelligent topic labels from topic words."""
    try:
        import openai
        
        # Set up OpenAI client
        client = openai.OpenAI(api_key=cfg.openai_api_key)
        
        label_map = {}
        all_topics = [t for t in topic_model.get_topics().keys() if t != -1]
        
        print(f"[labels] Generating intelligent topic labels using OpenAI for {len(all_topics)} topics...")
        
        for tid in all_topics:
            try:
                # Get top words for this topic
                topic_words = topic_model.get_topic(tid)[:10]  # Top 10 words
                words_list = [word for word, score in topic_words]
                words_str = ", ".join(words_list)
                
                # Create prompt for OpenAI
                prompt = f"""Αναλύοντας τις παρακάτω λέξεις-κλειδιά από ελληνικές κοινοβουλευτικές ερωτήσεις, δημιούργησε έναν σύντομο, περιγραφικό τίτλο θέματος (μέχρι 4 λέξεις) που αντιπροσωπεύει το πραγματικό περιεχόμενο:

Λέξεις-κλειδιά: {words_str}

Παράδειγμα: Αν οι λέξεις είναι "συνταξεις, αποστρατεια, στρατιωτικων" → "Στρατιωτικές Συντάξεις"
Αν οι λέξεις είναι "αγροτες, γεωργια, καλλιεργειες" → "Αγροτική Πολιτική"

Απάντησε ΜΟΝΟ με τον τίτλο θέματος, χωρίς εξηγήσεις:"""

                response = client.chat.completions.create(
                    model=cfg.openai_model,
                    messages=[
                        {"role": "system", "content": "Είσαι ειδικός αναλυτής πολιτικού περιεχομένου που δημιουργεί σύντομους, ακριβείς τίτλους θεμάτων."},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=50,
                    temperature=0.3
                )
                
                label = response.choices[0].message.content.strip()
                # Clean up the label
                label = label.replace('"', '').replace("'", "").strip()
                if not label or len(label) < 3:
                    # Fallback to word combination
                    label = " & ".join(words_list[:3])
                
                label_map[tid] = label
                print(f"[labels] Topic {tid}: {words_str[:50]}... → {label}")
                
            except Exception as e:
                print(f"[labels] Error generating label for topic {tid}: {e}")
                # Fallback to word combination
                words_list = [word for word, score in topic_words[:3]]
                label_map[tid] = " & ".join(words_list) if words_list else f"Topic {tid}"
        
        return label_map
        
    except Exception as e:
        print(f"[labels] Error with OpenAI labeling: {e}")
        return _fallback_label_map(topic_model)


def _fallback_label_map(topic_model: BERTopic) -> Dict[int, str]:
    """Fallback method for creating topic labels without OpenAI."""
    label_map = {}
    
    # Create meaningful topic labels from the most important content words
    # Skip addressee/title words and focus on actual subject matter
    addressee_words = {
        'υπουργον', 'υπουργος', 'υπουργου', 'υπουργω', 'υπουργε',
        'προεδρον', 'προεδρος', 'προεδρου', 'προεδρω', 'προεδρε',
        'ερωταται', 'ερωτησις', 'ερωτηση', 'ερωτησεων', 'ερωτηματα',
        'βουλης', 'βουλη', 'βουλην', 'προεδρειο', 'υπηρεσιων',
        'γεωργιας', 'παιδειας', 'μεταφορων', 'υγειας', 'οικονομιας',
        'εσωτερικων', 'εξωτερικων', 'δικαιοσυνης', 'αναπτυξης'
    }
    
    all_topics = [t for t in topic_model.get_topics().keys() if t != -1]
    for tid in all_topics:
        # Get top words for this topic
        topic_words = topic_model.get_topic(tid)
        
        # Filter out addressee words and focus on content
        content_words = []
        for word, score in topic_words:
            if word.lower() not in addressee_words and len(word) > 2:
                content_words.append(word)
        
        # Create meaningful label from content words
        if len(content_words) >= 3:
            label_map[tid] = f"{content_words[0]} & {content_words[1]} & {content_words[2]}"
        elif len(content_words) >= 2:
            label_map[tid] = f"{content_words[0]} & {content_words[1]}"
        elif len(content_words) >= 1:
            label_map[tid] = content_words[0]
        else:
            # Fallback to original words if no content words found
            words = [w for (w, _) in topic_words[:3]]
            if words:
                label_map[tid] = " & ".join(words)
            else:
                label_map[tid] = f"Topic {tid}"
    
    return label_map


def _ensure_label_map(topic_model: BERTopic, cfg: Config) -> Dict[int, str]:
    """Create intelligent topic labels, preferring OpenAI analysis over simple word combinations."""
    
    if cfg.use_openai:
        label_map = _generate_openai_topic_labels(topic_model, cfg)
    else:
        label_map = _fallback_label_map(topic_model)
    
    print(f"[labels] Final topic labels: {label_map}")
    
    try:
        topic_model.set_topic_labels(label_map)
    except Exception:
        pass
    return label_map


# ---------- Plotting ----------
def _plot_topic_frequency(df_assign: pd.DataFrame, labels: Dict[int, str], fig_path: Path):
    d = df_assign[df_assign["topic"] != -1].copy()
    freq = d["topic"].value_counts().sort_values(ascending=False)
    topics_order = list(freq.index)
    
    # Use the actual topic labels
    max_label_length = 60
    label_order = []
    for t in topics_order:
        # Get the topic label
        topic_label = labels.get(t, f"Topic {t}")
        if len(topic_label) > max_label_length:
            topic_label = topic_label[:max_label_length-3] + "..."
        label_order.append(topic_label)

    # Adjust figure size based on number of topics and label length
    fig_height = max(6, 0.6 * len(topics_order))
    fig_width = max(12, max(len(label) for label in label_order) * 0.12)
    
    plt.figure(figsize=(fig_width, fig_height))
    sns.barplot(x=freq.values, y=label_order, orient="h", palette="viridis")
    plt.xlabel("Αριθμός ερωτήσεων", fontsize=12)
    plt.ylabel("Θέματα (Topic Labels)", fontsize=12)
    plt.title("Συχνότητες θεμάτων στο Σώμα των Ερωτήσεων", fontsize=14, pad=20)
    
    # Adjust layout to prevent label truncation
    plt.subplots_adjust(left=0.45, right=0.95, top=0.92, bottom=0.08)
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()


def _plot_party_topic_heatmap(df_assign: pd.DataFrame, party_col: str, labels: Dict[int, str], fig_path: Path, cfg: Config):
    d = df_assign[df_assign["topic"] != -1].copy()
    
    # Filter out excluded parties based on configuration
    d = _filter_parties(d, party_col, cfg)
    
    if len(d) == 0:
        print("[warn] No valid party data after filtering. Skipping party-topic heatmap.")
        return
    
    # Use topic labels with appropriate truncation for heatmap display
    max_label_length = 40
    topic_labels = {}
    for topic_id, topic_label in labels.items():
        if len(topic_label) > max_label_length:
            topic_labels[topic_id] = topic_label[:max_label_length-3] + "..."
        else:
            topic_labels[topic_id] = topic_label
    
    d["topic_label"] = d["topic"].map(topic_labels)
    crosstab = pd.crosstab(d[party_col], d["topic_label"])
    crosstab_pct = crosstab.div(crosstab.sum(axis=1).replace(0, np.nan), axis=0) * 100.0
    crosstab_pct = crosstab_pct.fillna(0.0)

    # Calculate appropriate figure size
    fig_width = max(12, min(22, 4 + 0.9 * crosstab_pct.shape[1]))
    fig_height = max(6, min(15, 3 + 0.8 * crosstab_pct.shape[0]))
    
    plt.figure(figsize=(fig_width, fig_height))
    sns.heatmap(crosstab_pct, cmap="viridis", linewidths=.5, linecolor="white", 
                annot=True, fmt='.1f', cbar_kws={'label': '% εγγράφων'})
    plt.title("Κατανομή θεμάτων ανά πολιτικό κόμμα (Topic Labels)", fontsize=14, pad=20)
    plt.xlabel("Θέματα (Topic Labels)", fontsize=12)
    plt.ylabel("Κόμμα", fontsize=12)
    
    # Rotate x-axis labels for better readability
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()


def _plot_party_stacked_bars(df_assign: pd.DataFrame, party_col: str, labels: Dict[int, str], fig_path: Path, cfg: Config, top_k_topics: int = 8):
    d = df_assign[df_assign["topic"] != -1].copy()
    
    # Filter out excluded parties based on configuration
    d = _filter_parties(d, party_col, cfg)
    
    if len(d) == 0:
        print("[warn] No valid party data after filtering. Skipping party stacked bars.")
        return
    
    topic_counts = d["topic"].value_counts()
    top_topics = list(topic_counts.head(top_k_topics).index)
    d = d[d["topic"].isin(top_topics)].copy()
    
    # Use topic labels for legend
    max_label_length = 35
    topic_labels = {}
    for topic_id, topic_label in labels.items():
        if topic_id in top_topics:
            if len(topic_label) > max_label_length:
                topic_labels[topic_id] = topic_label[:max_label_length-3] + "..."
            else:
                topic_labels[topic_id] = topic_label
    
    d["topic_label"] = d["topic"].map(topic_labels)

    crosstab = pd.crosstab(d[party_col], d["topic_label"])
    crosstab = crosstab[crosstab.sum(axis=0).sort_values(ascending=False).index]
    crosstab_pct = crosstab.div(crosstab.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)

    # Calculate figure size
    fig_width = max(14, min(22, 10 + len(crosstab_pct.columns) * 0.6))
    fig_height = max(6, min(12, 4 + len(crosstab_pct.index) * 0.5))
    
    plt.figure(figsize=(fig_width, fig_height))
    bottom = np.zeros(len(crosstab_pct))
    parties = list(crosstab_pct.index)
    colors = plt.cm.Set3(np.linspace(0, 1, len(crosstab_pct.columns)))
    
    for i, topic_label in enumerate(crosstab_pct.columns):
        vals = crosstab_pct[topic_label].values
        plt.barh(parties, vals, left=bottom, label=topic_label, color=colors[i])
        bottom += vals
    
    plt.legend(bbox_to_anchor=(1.02, 1.0), loc="upper left", title="Θέματα (Topic Labels)", 
               fontsize=8, title_fontsize=10)
    plt.xlabel("Ποσοστό εγγράφων (%)", fontsize=12)
    plt.ylabel("Κόμμα", fontsize=12)
    plt.title(f"Κατανομή κορυφαίων {len(crosstab_pct.columns)} θεμάτων ανά κόμμα (Topic Labels)", 
              fontsize=13, pad=20)
    
    # Improve layout
    plt.subplots_adjust(left=0.15, right=0.65, top=0.9, bottom=0.1)
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()


def _plot_topic_similarity_heatmap(topic_model: BERTopic, labels: Dict[int, str], fig_path: Path):
    if topic_model.topic_embeddings_ is None:
        return
    valid_tids = [t for t in topic_model.get_topics().keys() if t != -1]
    emb = np.vstack([topic_model.topic_embeddings_[t] for t in valid_tids])
    sim = cosine_similarity(emb)
    
    # Use topic labels for better display
    max_label_length = 35
    topic_labels_order = []
    for t in valid_tids:
        topic_label = labels.get(t, f"Topic {t}")
        if len(topic_label) > max_label_length:
            topic_label = topic_label[:max_label_length-3] + "..."
        topic_labels_order.append(topic_label)

    # Calculate appropriate figure size
    n_topics = len(valid_tids)
    fig_size = max(10, min(18, 3 + 0.9 * n_topics))
    
    # Use clustermap for better visualization
    try:
        g = sns.clustermap(pd.DataFrame(sim, index=topic_labels_order, columns=topic_labels_order),
                          cmap="mako", linewidths=.5, figsize=(fig_size, fig_size),
                          cbar_kws={'label': 'Cosine Similarity'})
        g.fig.suptitle('Topic Similarity Heatmap (Topic Labels)', fontsize=14, y=1.02)
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close("all")
    except Exception as e:
        print(f"[warn] Clustermap failed: {e}, using regular heatmap")
        # Fallback to regular heatmap
        plt.figure(figsize=(fig_size, fig_size))
        sns.heatmap(pd.DataFrame(sim, index=topic_labels_order, columns=topic_labels_order),
                   cmap="mako", linewidths=.5, annot=True, fmt='.2f',
                   cbar_kws={'label': 'Cosine Similarity'})
        plt.title('Topic Similarity Heatmap (Topic Labels)', fontsize=14, pad=20)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        plt.close()


def _plot_umap_topics_2d(topic_model: BERTopic, labels: Dict[int, str], fig_path: Path, random_state: int = 42):
    if topic_model.topic_embeddings_ is None:
        return
    valid_tids = [t for t in topic_model.get_topics().keys() if t != -1]
    emb = np.vstack([topic_model.topic_embeddings_[t] for t in valid_tids])
    reducer = umap.UMAP(n_neighbors=10, n_components=2, min_dist=0.1, metric="cosine", random_state=random_state)
    xy = reducer.fit_transform(emb)
    
    # Use topic labels for better display
    max_label_length = 30
    topic_labels = []
    for t in valid_tids:
        topic_label = labels.get(t, f"Topic {t}")
        if len(topic_label) > max_label_length:
            topic_label = topic_label[:max_label_length-3] + "..."
        topic_labels.append(topic_label)
    
    df_plot = pd.DataFrame({"x": xy[:, 0], "y": xy[:, 1], "topic": valid_tids, "topic_label": topic_labels})
    
    plt.figure(figsize=(14, 10))
    
    # Create scatter plot with different colors for each topic
    unique_labels = df_plot["topic_label"].unique()
    colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
    
    for i, topic_label in enumerate(unique_labels):
        mask = df_plot["topic_label"] == topic_label
        plt.scatter(df_plot[mask]["x"], df_plot[mask]["y"], 
                   c=[colors[i]], s=250, alpha=0.7, label=topic_label, edgecolors='black', linewidth=1)
    
    # Add topic IDs on the plot points for reference
    for _, r in df_plot.iterrows():
        plt.annotate(f"T{r['topic']}", (r["x"], r["y"]), 
                    fontsize=11, ha="center", va="center", fontweight='bold', color='white')
    
    plt.title("Χαρτογράφηση Θεμάτων (UMAP 2D - Topic Labels)", fontsize=16, pad=20)
    plt.xlabel("UMAP-1", fontsize=12)
    plt.ylabel("UMAP-2", fontsize=12)
    
    # Place legend outside the plot
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8, title="Topic Labels")
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close()


def _save_interactive_visuals(topic_model: BERTopic, html_dir: Path, fig_dir: Path, words_per_topic: int):
    """Save interactive visualizations, with simplified error handling to avoid hanging."""
    print("[visuals] Generating interactive visualizations...")
    
    # Barchart visualization
    try:
        print("[visuals] Creating barchart...")
        fig = topic_model.visualize_barchart()  # Use minimal parameters to avoid compatibility issues
        fig.write_html(str(html_dir / "barchart.html"))
        print(f"[visuals] ✓ Saved barchart HTML")
    except Exception as e:
        print(f"[warn] Barchart visualization failed: {e}")

    # Topics visualization  
    try:
        print("[visuals] Creating topics plot...")
        fig = topic_model.visualize_topics()
        fig.write_html(str(html_dir / "topics.html"))
        print(f"[visuals] ✓ Saved topics HTML")
    except Exception as e:
        print(f"[warn] Topics visualization failed: {e}")

    # Skip hierarchy and heatmap for now to avoid hanging
    print("[visuals] Skipping hierarchy and heatmap visualizations to prevent hanging.")
    print("[visuals] You can generate these manually later if needed.")
    
    print("[visuals] Interactive visualizations completed.")


# ---------- Public API ----------
def run_pipeline(cfg: Config) -> Tuple[BERTopic, pd.DataFrame, Dict[int, str], pd.DataFrame]:
    """
    Run the full pipeline with the given configuration.
    Returns: (topic_model, df_assign, labels, topic_info)
    """
    # Check OpenAI version compatibility
    if cfg.use_openai:
        _check_openai_version()
    
    _ensure_dirs(cfg)

    # Read Excel
    excel_path = _find_excel_file(cfg)
    print(f"[io] Reading Excel: {excel_path}")
    df = pd.read_excel(excel_path)

    # Prepare docs
    stopwords = _load_stopwords(cfg)
    vectorizer = _build_vectorizer(cfg, stopwords)
    docs = _prepare_docs(df, cfg.text_column)
    print(f"[data] Loaded {len(docs)} documents.")

    # Fit model
    topic_model = _build_topic_model(cfg, vectorizer)
    print("[fit] Fitting BERTopic... (downloads on first run)")
    topics, probs = topic_model.fit_transform(docs)

    # Build labels
    labels = _ensure_label_map(topic_model, cfg)

    # Assignments
    df_assign = pd.DataFrame({
        "doc_id": np.arange(len(docs)),
        "topic": topics,
        "topic_label": [labels.get(t, "Outliers") if t != -1 else "Outliers" for t in topics],
        "prob": [float(np.max(p)) if p is not None else np.nan for p in probs],
    })
    if cfg.party_column in df.columns:
        df_assign[cfg.party_column] = df[cfg.party_column].astype(str).fillna("Unknown").values
    else:
        df_assign[cfg.party_column] = "Unknown"

    # Save core outputs
    df_assign.to_csv(cfg.out_dir / "doc_topics.csv", index=False, encoding="utf-8")
    info = topic_model.get_topic_info()
    info.to_csv(cfg.out_dir / "topic_info.csv", index=False, encoding="utf-8")
    try:
        topic_model.save(str(cfg.out_dir / "bertopic_model"))
    except Exception as e:
        print(f"[warn] Could not save BERTopic model: {e}")

    # Static plots
    print("[plots] Generating static plots...")
    _plot_topic_frequency(df_assign, labels, cfg.fig_dir / "topic_frequencies.png")
    _plot_party_topic_heatmap(df_assign, cfg.party_column, labels, cfg.fig_dir / "party_topic_heatmap.png", cfg)
    _plot_party_stacked_bars(df_assign, cfg.party_column, labels, cfg.fig_dir / "party_topic_stacked.png", cfg, top_k_topics=7)
    _plot_topic_similarity_heatmap(topic_model, labels, cfg.fig_dir / "topic_similarity_clustermap.png")
    _plot_umap_topics_2d(topic_model, labels, cfg.fig_dir / "topics_umap_2d.png", random_state=cfg.random_state)
    print("[plots] ✓ Static plots completed")

    # Interactive visuals
    _save_interactive_visuals(topic_model, cfg.html_dir, cfg.fig_dir, cfg.words_per_topic)

    print("\n[done] Outputs:")
    print(f"  - CSVs in: {cfg.out_dir}")
    print(f"  - Static figures in: {cfg.fig_dir}")
    print(f"  - Interactive HTML in: {cfg.html_dir}")
    print("Tip: Open 'interactive/barchart.html' or 'interactive/topics.html' in a browser.")

    return topic_model, df_assign, labels, info


def quickstart() -> Tuple[BERTopic, pd.DataFrame, Dict[int, str], pd.DataFrame]:
    """
    Convenience runner with sensible defaults; ideal for IDEs.
    - Auto-detects a single .xlsx in the working directory (prefers 'corpus.xlsx').
    - Uses 'text' as text column and 'party' as party column by default.
    - Tries configured stopwords path, then './stopwords.txt', then built-in fallback.
    - OpenAI labels enabled by default but requires setting the API key in Config.openai_api_key.

    Returns: (topic_model, df_assign, labels, info)
    """
    cfg = Config()
    return run_pipeline(cfg)


# ---------- Main execution block ----------
if __name__ == "__main__":
    print("="*60)
    print("🚀 BERTopic Greek Parliamentary Questions Analysis")
    print("="*60)
    print()
    print("Starting topic modeling pipeline...")
    print("This may take a few minutes on first run (downloads models).")
    print()
    
    try:
        # Run the pipeline with default configuration
        topic_model, df_assign, labels, info = quickstart()
        
        print("\n" + "="*60)
        print("✅ SUCCESS! Topic modeling completed successfully!")
        print("="*60)
        
        # Print summary statistics
        n_topics = len([t for t in labels.keys() if t != -1])
        n_docs = len(df_assign)
        n_outliers = len(df_assign[df_assign['topic'] == -1])
        
        print(f"\n📊 Summary:")
        print(f"   • Total documents processed: {n_docs:,}")
        print(f"   • Topics discovered: {n_topics}")
        print(f"   • Outlier documents: {n_outliers} ({n_outliers/n_docs*100:.1f}%)")
        
        print(f"\n📁 Output files saved to:")
        cfg = Config()
        print(f"   • CSV files: {cfg.out_dir}")
        print(f"   • Static plots: {cfg.fig_dir}")
        print(f"   • Interactive HTML: {cfg.html_dir}")
        
        print(f"\n💡 Next steps:")
        print(f"   • Open '{cfg.html_dir}/barchart.html' in your browser")
        print(f"   • Check '{cfg.out_dir}/doc_topics.csv' for document assignments")
        print(f"   • Review '{cfg.out_dir}/topic_info.csv' for topic details")
        
        print("\n🎉 Analysis complete!")
        
    except Exception as e:
        print("\n" + "="*60)
        print("❌ ERROR: Topic modeling failed!")
        print("="*60)
        print(f"\nError details: {str(e)}")
        print(f"\nError type: {type(e).__name__}")
        
        print(f"\n🔧 Troubleshooting tips:")
        print(f"   • Make sure your Excel file exists and has 'text' and 'party' columns")
        print(f"   • Check that your OpenAI API key is valid (if using OpenAI features)")
        print(f"   • Verify you have sufficient disk space for outputs")
        print(f"   • Ensure your data contains meaningful text content")
        
        import traceback
        print(f"\n📋 Full error traceback:")
        traceback.print_exc()
        
        print(f"\n💬 For help, check the module documentation or run in interactive mode:")
        print(f"   >>> from bertopic_greek_parliament_module import Config, run_pipeline")
        print(f"   >>> cfg = Config()  # Customize settings as needed")
        print(f"   >>> topic_model, df_assign, labels, info = run_pipeline(cfg)")
        
        raise  # Re-raise the exception so the script exits with error code
