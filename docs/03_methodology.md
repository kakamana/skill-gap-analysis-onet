# Methodology — Skill Gap Analysis

Three steps, one API:
1. **Embed** the skill names (TF-IDF as a fallback for sentence embeddings) — feeds the production-grade upgrade path.
2. **Match** an employee's 40-d skill-score vector to each role's 40-d required-vector via cosine similarity.
3. **Rank** the gaps and attach a months-of-effort estimate per skill.

---

## 1. EDA plan
- Skill-score distribution per skill (uniform 1-3 baseline + spike at 4-5 for strengths).
- Role-profile sparsity: how many roles require ≥ 4 in each skill?
- Pairwise role similarity heatmap — sanity-check that "Data Scientist" sits near "ML Engineer," far from "Construction Foreman."

## 2. Why O*NET as the taxonomy
- **Public, free, and detailed** — 35 skills + 52 abilities + work-context attributes per SOC code.
- **Comparable across industries** — every job is tagged with the same vocabulary.
- **Used by US Department of Labor** — defensible to leadership as "not invented here."
- **Limitation:** US-centric SOC codes; mapping international roles is a manual step in the production extension.

In this build we use a *subset* of 40 O*NET-inspired skills (see `src/skill_gap/data.py::SKILLS`). The full 35-skill + 52-ability join is the next step.

## 3. Skill-name embedding (TF-IDF)

Every skill is a short multi-word phrase ("Critical Thinking", "Machine Learning"). We fit a TF-IDF vectorizer over the *skill names* themselves (n-grams 1–2, sublinear TF):

$$ \text{tfidf}(t, s) = (1 + \log f_{t,s}) \cdot \log\frac{N + 1}{n_t + 1} + 1 $$

This gives a per-skill embedding $\mathbf{e}_s \in \mathbb{R}^V$ that is robust to small phrasing differences across role libraries (e.g. "Programming" vs "Programming Skills"). The sentence-transformers upgrade replaces $\mathbf{e}_s$ with a contextual embedding without touching the rest of the pipeline.

## 4. Cosine match

The employee vector $\mathbf{u} \in \mathbb{R}^{40}$ holds skill scores 1–5; the role vector $\mathbf{v} \in \mathbb{R}^{40}$ holds required levels 1–5. Match score:

$$ \text{score}(\mathbf{u}, \mathbf{v}) = \cos(\mathbf{u}, \mathbf{v}) = \frac{\mathbf{u}^\top \mathbf{v}}{\lVert \mathbf{u}\rVert\, \lVert \mathbf{v}\rVert} \in [0, 1] $$

(All entries are non-negative so the cosine is bounded in [0, 1].)

We pick cosine over Euclidean L2 because employee profiles vary in *magnitude* (some employees rate themselves higher overall), and we want the **shape** of the profile to drive the match, not the absolute level.

## 5. Gap ranking

Per-skill gap is a simple non-negative difference, restricted to skills the role actually needs (`required ≥ 3`):

$$ g_s = \max(0,\; v_s - u_s) \quad \text{for } s \text{ with } v_s \geq 3 $$

Sorted descending, top-K returned. Each gap carries a **months-of-effort estimate**:

$$ \text{months}_s = g_s \cdot c_s $$

with $c_s$ a per-skill family multiplier (technical skills ~1.0–2.0 mo/point, communication skills ~0.5 mo/point) — see `EFFORT_MONTHS_PER_POINT` in `src/skill_gap/serve.py`. This is a heuristic, not a measured outcome; flagged as such in the model card.

## 6. Cross-validation
- **Synthetic ground-truth:** each employee's strongest 4-8 skills are recorded at generation time. The "correct" target role is the one whose key-skill set has the highest Jaccard with the employee's strengths. We then measure precision @5 of the cosine matcher against this oracle.

## 7. Evaluation metrics
| Component | Primary | Secondary |
|-----------|---------|-----------|
| Cosine match | Precision @5 | Recall @10, NDCG@5 |
| Gap ranking | Top-3 gap recall | Spearman vs ground-truth gap order |
| Effort estimate | RMSE (months) | MAE per skill family |
| `/gap` | p95 latency | response payload size |

## 8. References
- Salton, *A Vector Space Model for Automatic Indexing*, 1975.
- US Department of Labor, *O*NET 28.1 Database*. https://www.onetcenter.org/database.html
- Reimers & Gurevych, *Sentence-BERT*, 2019 (production-grade embedding upgrade).
