"""Methods, limitations, attribution and AI-assistance disclosure."""

from __future__ import annotations

import streamlit as st

from jobscope import PIPELINE_VERSION, __version__
from jobscope.ui.theme import inject_css

inject_css()
st.markdown('<div class="js-eyebrow">Transparency</div>', unsafe_allow_html=True)
st.title("Methods & about")
st.caption(f"JobScope v{__version__} · pipeline v{PIPELINE_VERSION}")

st.markdown(
    """
### Data
* **Source:** [`lukebarousse/data_jobs`](https://huggingface.co/datasets/lukebarousse/data_jobs) on
  Hugging Face — about 786k data-related job postings from 2023, published under the **Apache-2.0**
  license by Luke Barousse. According to the dataset card the postings were collected from Google job
  search results; JobScope itself does not scrape any website.
* The hosted demo uses a **10% uniform random sample** (seed 42) of the raw rows; counts are therefore
  ~10% of the full dataset, while shares and medians are estimates of the full-data values.
* Postings belong to their original publishers. Figures describe *postings*, not hires or the whole
  labour market, and only the ~4% of postings that disclose pay inform salary statistics.

### Salary handling
* The source has **no currency column**. Currency is inferred **only** for United States postings
  (USD, flagged `inferred_from_country`). Everything else is `UNKNOWN` and excluded from comparisons —
  JobScope never compares different currencies.
* *Reported* = an annual figure in the source. *Estimated* = annualised from hourly (×2080), daily
  (×260), weekly (×52) or monthly (×12) pay; shown only when you opt in and always labelled.
* Groups with too few observations are flagged instead of ranked.

### NLP (classical, explainable — not an LLM)
* **Skill taxonomy** (`config/skills_taxonomy.yaml`): canonical skills, categories and aliases
  (e.g. `golang` → Go, `powerbi` → Power BI); noisy source tokens (`flow`, `word`, `wire`…) are
  flagged and hidden by default.
* **Skill extraction** from your text/resume: rule-based matching with token boundaries
  (C++, C#, node.js), longest-match overlap resolution, and ambiguity rules — terms such as
  “R”, “Go”, “C”, “Excel” or “Spark” are accepted only in a list next to other skills, so
  “I will go to the store” or “excel at communication” do not match. Each match shows how it was found.
* **TF-IDF** (scikit-learn) ranks explorer results by similarity to your query, and a class-based
  TF-IDF finds words that distinguish each role's job titles.

### Machine learning
* **Salary model:** Ridge regression on log salary with one-hot role/seniority/employment/state and
  skill indicators, 5-fold cross-validation against median baselines, empirical 80% prediction
  ranges. Coefficients are associations, not causal effects.
* **Skill gap:** demand-weighted coverage of each role's top-K skills plus cosine similarity — a
  transparent scoring rule, not a trained model.

### Known limitations
* Seniority is inferred from title keywords for this dataset (“Not specified” when none match).
* Role labels come from the dataset author's classifier and may contain errors.
* Duplicates are detected on (title, company, location, posting day); reposts on other days remain.
* The salary model explains roughly 40% of salary variance on the full dataset — use its ranges.

### Privacy
Uploaded resumes are processed in memory, never written to disk or logged, and discarded right after
skill extraction; only the detected skill names stay in your browser session.

### AI assistance disclosure
AI coding agents (Anthropic's Claude Code) assisted with implementing this project. The project owner
is responsible for reviewing, validating and making final decisions about the code, analyses and
claims presented here.
"""
)
