"""
Shared settings and helper functions for the notebooks.

Every notebook imports from this file, so all methods use exactly the same
text cleaning, stop words and statistics. That keeps the comparison between
K-means, LDA and HDBSCAN fair, and keeps the notebooks short.

Usage (from a notebook in the notebooks/ folder):
    from functions import clean_text, VECTORIZER_PARAMS, cramers_v
"""
import re

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# ---------------------------------------------------------------------------
# Paths and settings
# ---------------------------------------------------------------------------
RANDOM_STATE = 42  # used in every random step, so results can be reproduced
DATA_DIR = "../data"
RAW_FILE = f"{DATA_DIR}/CCDB_Export_4_November_2022_through_August_2023.zip"

# ---------------------------------------------------------------------------
# Stop words (K-means, LDA and the decision tree)
# ---------------------------------------------------------------------------
# Company names: the clustering should find WHAT the problem is, not WHICH
# company the complaint is about (that is already in the "Company" column).
COMPANY_NAMES = {
    "wells", "fargo", "chase", "jpmorgan", "paypal", "capital", "affirm",
    "mohela", "navient", "nelnet", "citi", "citibank", "synchrony",
    "amex", "barclays", "coinbase", "santander", "ally", "truist",
    "america", "venmo",
}

# Generic complaint words describe HOW the customer complained, not WHAT about.
COMPLAINT_WORDS = {
    "told", "called", "received", "did", "company", "consumer",
    "information", "said", "asked", "stated", "contacted",
}

STOP_WORDS = sorted(ENGLISH_STOP_WORDS | COMPANY_NAMES | COMPLAINT_WORDS)

# Same settings for every TF-IDF and Bag of Words matrix:
# min_df=20  -> drop words in fewer than 20 complaints (typos, names)
# max_df=0.5 -> drop words in more than half of all complaints (too general)
VECTORIZER_PARAMS = {"stop_words": STOP_WORDS, "min_df": 20, "max_df": 0.5}

# ---------------------------------------------------------------------------
# Company names for the embedding model (04_hdbscan)
# ---------------------------------------------------------------------------
# The embedding model reads whole sentences, so names are replaced with
# "the company" instead of being removed. The list is longer than
# COMPANY_NAMES because the embeddings revealed more company clusters.
COMPANY_REGEX = re.compile(
    r"\b(wells fargo|bank of america|boa|jpmorgan|chase|capital ?one|capitol one|"
    r"paypal|venmo|zelle|cash ?app|cashapp|affirm|mohela|navient|nelnet|citibank|citi|"
    r"synchrony|american express|amex|barclays?|coinbase|santander|ally|truist|pnc|"
    r"discover|navy federal( credit union)?|nfcu|chime|huntington|usaa|marcus|"
    r"goldman sachs|lowes|wise|western union|td bank|fifth third)\b",
    flags=re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Text cleaning
# ---------------------------------------------------------------------------
def clean_text(text):
    """Full cleaning for TF-IDF and Bag of Words.

    Lower case, removes CFPB's masking (XXXX), amounts ({$500.00}),
    digits, punctuation and extra spaces.
    """
    text = text.lower()
    text = re.sub(r"\bx{2,}\b", " ", text)        # masking: XXXX, XX/XX/2023
    text = re.sub(r"\{\$[\d,.]+\}", " ", text)    # amounts, e.g. {$500.00}
    text = re.sub(r"[^a-z\s]", " ", text)         # digits and punctuation
    text = re.sub(r"\s+", " ", text).strip()      # extra spaces
    return text


def light_clean(text):
    """Light cleaning for the embedding model, which understands full sentences.

    Removes masking and amounts and replaces company names with "the company",
    but keeps case, punctuation and stop words ("not", "never" carry meaning).
    """
    text = re.sub(r"\bX{2,}\b", " ", text)            # masking
    text = re.sub(r"\{\$[\d,.]+\}", " ", text)        # amounts
    text = COMPANY_REGEX.sub("the company", text)     # company names
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def cramers_v(data, column, target="received_relief"):
    """Chi-square test of independence between a grouping and the outcome.

    Returns chi2, p-value, degrees of freedom and Cramér's V
    (effect size from 0 = no association to 1 = perfect association).
    With 100,000 rows almost every difference is significant, so
    Cramér's V is what tells us how STRONG the association is.
    """
    table = pd.crosstab(data[column], data[target])
    chi2, p, dof, _ = chi2_contingency(table)
    v = np.sqrt(chi2 / (table.values.sum() * (min(table.shape) - 1)))
    return {"chi2": chi2, "p": p, "dof": dof, "cramers_v": v}


# ---------------------------------------------------------------------------
# Interpreting groups (clusters / topics)
# ---------------------------------------------------------------------------
def top_terms_by_group(X, labels, terms, n=10):
    """Words with the highest average TF-IDF (or count) in each group.

    X      : document-term matrix (rows = complaints)
    labels : group label per complaint (same order as X)
    terms  : vectorizer.get_feature_names_out()
    """
    labels = np.asarray(labels)
    result = {}
    for group in sorted(set(labels)):
        mean = np.asarray(X[labels == group].mean(axis=0)).ravel()
        result[group] = list(terms[mean.argsort()[::-1][:n]])
    return result


def centroid_terms(kmeans, lsa, terms, n=10):
    """Translate K-means cluster centres (in LSA space) back to words."""
    centres = lsa[0].inverse_transform(kmeans.cluster_centers_)
    return {i: list(terms[row.argsort()[::-1][:n]]) for i, row in enumerate(centres)}


def print_top_terms(top_terms, labels=None, title=None):
    """Print the top words per group, with group size if labels are given."""
    if title:
        print(f"===== {title} =====")
    sizes = pd.Series(labels).value_counts() if labels is not None else None
    for group, words in top_terms.items():
        name = "NOISE" if group == -1 else f"Group {group:2d}"
        size = f" ({sizes[group]:6,d}, {sizes[group] / sizes.sum():4.0%})" if sizes is not None else ""
        print(f"{name}{size}: {', '.join(words)}")
    print()


def check_names(top_terms, expected):
    """Stop with a clear error if a group no longer matches its name.

    The group names were set by reading the top words. If a different
    package version ever numbers the groups differently, the names would
    silently be wrong. This check catches that.

    expected : {group number: a word that must be among its top words}
    """
    wrong = {g: w for g, w in expected.items() if w not in top_terms.get(g, [])}
    if wrong:
        raise ValueError(
            f"These groups no longer contain their key word: {wrong}. "
            "The group numbering has changed - review the top words and update the names."
        )
    print(f"OK: all {len(expected)} group names match their top words.")


def show_examples(df, column, value, n=5, max_chars=600, random_state=1):
    """Print product mix, relief rate and example texts for one group."""
    part = df[df[column] == value]
    print(f"{column} = {value}: {len(part):,} complaints\n")
    print("Share per product:")
    print(part["Product"].value_counts(normalize=True).round(2).to_string())
    print(f"\nReceived relief: {part['received_relief'].mean():.1%} "
          f"(all complaints: {df['received_relief'].mean():.1%})")
    for text in part["Consumer complaint narrative"].sample(n, random_state=random_state):
        print("\n---\n", text[:max_chars])
