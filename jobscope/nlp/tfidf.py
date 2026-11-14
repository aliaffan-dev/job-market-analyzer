"""TF-IDF utilities (scikit-learn). Transparent, classical NLP — no LLMs.

* :func:`rank_documents` — relevance ranking of job postings for a free-text query
  (cosine similarity between TF-IDF vectors of the query and of "title + skills" documents).
* :func:`distinctive_terms` — class-based TF-IDF: terms that characterise one group (e.g. a role)
  versus the other groups.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# Keeps tokens like c++, c#, node.js, power-bi, t-sql while lower-casing.
TOKEN_PATTERN = r"(?u)\b[\w][\w+#.\-]*[\w+#]|\b\w\b"
# Words of 2+ characters starting with a letter (drops numbers such as salaries or years in
# titles, and single letters such as the "H" in French "(H/F)" titles).
WORD_PATTERN = r"(?u)\b[^\W\d_][\w+#.\-]*[\w+#]"


def rank_documents(query: str, documents: Sequence[str]) -> np.ndarray:
    """Return cosine-similarity scores (0..1) of ``query`` against each document.

    Scores are all zeros when the query is empty or shares no vocabulary with the corpus.
    """
    if not documents:
        return np.zeros(0)
    if not query or not query.strip():
        return np.zeros(len(documents))
    vectorizer = TfidfVectorizer(
        token_pattern=TOKEN_PATTERN, ngram_range=(1, 2), sublinear_tf=True, min_df=1
    )
    try:
        matrix = vectorizer.fit_transform(list(documents))
    except ValueError:  # empty vocabulary (e.g. all documents blank)
        return np.zeros(len(documents))
    query_vec = vectorizer.transform([query])
    return linear_kernel(query_vec, matrix).ravel()


def distinctive_terms(
    texts: Sequence[str],
    groups: Sequence[str],
    top_n: int = 10,
    stop_words: str | list[str] | None = "english",
    min_group_docs: int = 5,
    min_share: float = 0.01,
) -> pd.DataFrame:
    """Class-based TF-IDF: the most distinctive terms of each group.

    For term *t* and group *g*:

    * ``tf(t, g)`` = share of the group's texts that contain *t* (binary presence);
    * ``idf(t)``   = ``log(G / df(t))`` where ``G`` is the number of groups and ``df(t)`` the
      number of groups in which *t* reaches ``min_share``;
    * ``weight``   = ``tf × idf``. Terms common to every group get weight 0, so generic words
      such as "data" never dominate; terms rarer than ``min_share`` within a group are ignored
      (this suppresses one-off tokens, typos and foreign-language fragments).

    Returns columns ``group, term, weight, share, rank``. Groups with fewer than
    ``min_group_docs`` texts are skipped.
    """
    columns = ["group", "term", "weight", "share", "rank"]
    frame = pd.DataFrame({"text": list(texts), "group": list(groups)}).dropna()
    if frame.empty:
        return pd.DataFrame(columns=columns)
    sizes = frame.groupby("group")["text"].size()
    frame = frame[frame["group"].isin(sizes[sizes >= min_group_docs].index)]
    if frame["group"].nunique() < 2:
        return pd.DataFrame(columns=columns)
    vectorizer = CountVectorizer(token_pattern=WORD_PATTERN, stop_words=stop_words, binary=True)
    try:
        matrix = vectorizer.fit_transform(frame["text"].tolist())
    except ValueError:  # empty vocabulary
        return pd.DataFrame(columns=columns)
    vocab = np.array(vectorizer.get_feature_names_out())
    group_names = sorted(frame["group"].unique())
    codes = frame["group"].map({g: i for i, g in enumerate(group_names)}).to_numpy()
    shares = np.vstack(
        [np.asarray(matrix[codes == i].mean(axis=0)).ravel() for i in range(len(group_names))]
    )
    present = shares >= min_share
    df = present.sum(axis=0)
    idf = np.log(len(group_names) / np.maximum(df, 1))
    weights = np.where(present, shares * idf, 0.0)
    rows = []
    for i, group in enumerate(group_names):
        order = np.argsort(-weights[i])[:top_n]
        for rank, j in enumerate(order, start=1):
            if weights[i, j] <= 0:
                break
            rows.append(
                {
                    "group": group,
                    "term": vocab[j],
                    "weight": float(weights[i, j]),
                    "share": float(shares[i, j]),
                    "rank": rank,
                }
            )
    return pd.DataFrame(rows, columns=columns)
