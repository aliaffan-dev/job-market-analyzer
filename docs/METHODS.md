# NLP & machine-learning methods

JobScope uses **classical, explainable techniques only**. Nothing in the product calls a large
language model or a paid API, and nothing is described as "AI understanding" of text.

## 1. Skill taxonomy (`config/skills_taxonomy.yaml`)

* ~250 canonical skills in 13 categories, each with a display name, aliases, and optional rules:
  * `ambiguous: true` — the bare name is a common word or a single letter (R, Go, C, Excel, Spark,
    Word, Swift, Rust…); it is not matched freely in text.
  * `context_terms` — case-sensitive bare forms accepted only in list context (see §2).
  * `exclude_patterns` — regexes that veto readings such as “excel at”.
  * `source_quality: low` — dataset tokens that are usually false positives in the source
    (`flow`, `word`, `wire`, `unify`, `symphony`, `arch`, `terminal`…); analytics hide them by
    default and the UI offers a toggle.
* The taxonomy also normalises dataset tokens: `golang`→Go, `powerbi`→Power BI, `mongo`→MongoDB,
  `no-sql`→NoSQL, `node`→Node.js… Unknown tokens are kept (category *Uncategorised*) and listed in
  the quality report so the taxonomy can be extended.
* Loading validates categories, alias conflicts (one alias → two skills is rejected) and regexes.

## 2. Rule-based skill extraction (`jobscope/nlp/extractor.py`)

1. **Confident matches** — every alias (and the id/name of non-ambiguous skills) is matched
   case-insensitively with custom token boundaries that respect `+ # . -`, so `C++`, `C#`,
   `node.js`, `T-SQL` work, and `java` never fires inside `javascript`, nor `sql` inside
   `PostgreSQL`/`NoSQL`. Overlaps keep the longest span (`SQL Server` beats `SQL`).
2. **Context-confirmed matches** — ambiguous bare terms are matched case-sensitively and accepted
   only when (a) delimited as a list item (commas, slashes, pipes, bullets, “and/or”, line
   boundaries, or a lead-in such as “in/with/using” followed by a delimiter) **and** (b) a confident
   skill lies within 60 characters. A stricter right boundary rejects `R&D`, `Go-to`, `C-level`.
3. Each match records the matched text, span, method (`alias` / `list_context`) and confidence
   (`high` / `medium`), shown to the user in the Skill gap analyzer.
4. **Negation** (`jobscope/nlp/negation.py`, NegEx-style rules) runs after matching. Negated
   mentions move from `matches` to `negated` (with the cue and its direction), so they don't count
   as skills the user has. Negated words still act as list neighbours in step 2, so ambiguity
   handling is unchanged.
   * **Cue before the skill:** *no, not, never, without, none, neither, nor, lack(ing), unfamiliar,
     zero, cannot* and *n't* words (“No Java experience”, “Never used SQL”, “I don't know Docker”).
   * **Cue after the skill:** *not / n't* + *required, needed, necessary, mandatory, essential,
     expected, must…* (“Java experience is not required”, “SQL isn't strictly necessary”).
   * **Where negation stops:** at sentence punctuation (`. ! ? ; :`), line breaks, brackets,
     bullets, spaced dashes (“ - ”) and contrast words (*but, however, although, whereas, while,
     except…*). Inside a clause, a comma, slash, *and* or *or* continues the negation only when it
     sits directly between two skills (“No Java, Python or Scala”). Before the first skill, *or* and
     *nor* also continue it (“No experience or interest in Python”). Anything else ends it, so in
     “No Java experience and strong Python skills” only Java is negated.
   * **Limits:** the first skill must be within 6 words of the cue, and at most 3 other words may
     follow a skill before the negation ends. Phrases like *not only, not just, not limited to,
     no doubt* are not treated as negation.

**Tested behaviour:** `tests/test_extractor.py` has 14 true-positive cases, 15 false-match cases
(e.g. “I will go to the store”, “excel at communication”, “spark of creativity”, “R&D lead”,
“Swift delivery”, “Rust belt”), case sensitivity, metadata and empty input.
`tests/test_negation.py` covers negated, positive and mixed sentences, phrases that look negative
but aren't, ambiguous terms under negation, and real job titles that were wrongly negated before
fixes. Over all 233,955 distinct titles in the full dataset, the negation rules remove no skills,
as expected for titles that contain no real negation.

**Limitations:** a bare ambiguous term with no confident neighbour is missed (“Skills: R”), and
skills absent from the taxonomy are not found. Negation is rule-based with short windows, so it
misses distant or implicit negation (“Java? Not really.”) and treats double negatives (“not
unfamiliar with Java”) as negative. It also mishandles some idioms (“can't live without Python”
reads as negated) and doesn't check who the negation refers to (“my team has never used
Python”). There is no proficiency level, and scanned PDFs have no text to read.

## 3. Resume processing (`jobscope/nlp/resume.py`)

PDF (pypdf), DOCX (python-docx, paragraphs + tables) and TXT are read from in-memory bytes.
Nothing is written to disk or logged except sizes; the UI keeps only the detected skill ids and
discards the uploaded file from the session right after extraction (a test asserts no file
writes and no text in logs).

## 4. TF-IDF

* **Explorer relevance** (`rank_documents`): TF-IDF (unigrams + bigrams, sublinear tf) over
  “title + skills” of up to 5,000 filtered candidate postings; ranked by cosine similarity to the
  query. A lexical method — it matches words, not meaning.
* **Distinctive title terms** (`distinctive_terms`): class-based TF-IDF. For term *t* and role *g*:
  `tf = share of g's titles containing t`, `idf = log(G / number of roles where t reaches 1%)`,
  `weight = tf × idf`. Words common to every role (“data”) score 0; numbers and one-letter
  tokens are excluded. Computed on a reproducible sample of up to 60,000 titles.

## 5. Skill co-occurrence

For skills A and B among postings that list skills: `Jaccard = |A∩B| / |A∪B|`,
`lift = P(A∩B) / (P(A)·P(B))`. Computed in DuckDB over the top-N skills.

## 6. Skill gap scoring (`jobscope/services/skill_gap.py`)

* Role profile = share of the role's postings (with skills) mentioning each skill.
* **Demand-weighted coverage** over the role's top-K skills =
  `Σ share(skills you have) / Σ share(all top-K skills)` — the ranking score.
* **Cosine similarity** between the user's binary vector and the role's share vector (secondary).
* Missing skills tiered: core ≥ 30 %, common 10–30 %, niche < 10 % (configurable).
* **Fully-matched postings** = role postings whose every listed skill is in the user's set (SQL).

This is a transparent scoring rule, not a trained model.

## 7. Salary model (`jobscope/ml/salary_model.py`)

* **Data:** reported annual salaries in USD only (US postings; currency inferred from country).
  Estimated (annualised) and unknown-currency salaries are excluded.
* **Features:** one-hot role, seniority, primary employment type, US state (15 most common, rest
  pooled); remote flag; indicators for up to 60 skills present in ≥ 20 training postings.
* **Model:** `RidgeCV` (α chosen from 12 log-spaced values) on `log(salary)`.
* **Evaluation:** 5-fold shuffled K-fold, out-of-fold predictions; feature selection (top 60
  skills with ≥ 20 postings, top 15 US states) and baselines (overall median and per-role median)
  are recomputed inside each fold from training rows only.
* **Uncertainty:** the displayed range is the 10th–90th percentile of out-of-fold
  `actual / predicted` ratios applied to the point estimate (empirical ~80 % interval).
* **Explanation:** `exp(coef) − 1` = approximate % salary difference associated with a feature,
  other features fixed, relative to reference levels absorbed by the intercept.

**Measured results (re-evaluated 2026-12-15 with fold-internal feature selection):**

| Dataset | n | Model | MAE | Median AE | R² |
|---|---|---|---|---|---|
| Full (775,252 postings) | 15,542 | Overall median | $35,963 | $29,150 | −0.022 |
| | | Median per role | $30,470 | $22,500 | 0.188 |
| | | **Ridge** | **$26,067** | **$19,227** | **0.389** |
| 10 % sample (demo) | 1,556 | Overall median | $35,104 | $27,500 | −0.035 |
| | | Median per role | $30,716 | $23,132 | 0.169 |
| | | **Ridge** | **$27,279** | **$20,921** | **0.335** |

Training rows are ordered by `job_id` and folds use a fixed seed, so these figures are
reproducible for a given database and library versions (verified by repeated runs); the app
always shows the values computed at load time.

**Limitations:** explains roughly a third to two-fifths of salary variance; no company, city-level
or job-description features; seniority is inferred from titles; associations are not causal;
2023 US data only; USD inferred, not reported.
