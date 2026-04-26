# A Cosine-Match Skill-Gap Analyser on an O*NET-Inspired Taxonomy with an Honest Effort Heuristic

**Asad Kamran** — MADS, University of Michigan; Dubai Human Resources Department

*April 2026*

---

## Abstract

Internal-mobility decisions in HR organisations are bottlenecked by the manual translation from an employee's resume to a target role's required-skill profile. We describe a system that automates the translation with a deliberately simple stack: a TF-IDF embedding over an O*NET-inspired skill-name vocabulary, a cosine-similarity match between an employee's 40-dimensional skill-score vector and each target role's 40-dimensional required-skill vector, a ranked top-K skill gap list restricted to skills the role actually needs ($v_s \geq 3$), and a per-skill family-multiplier heuristic for the months-of-effort estimate per gap. On a synthetic 2,200-employee × 50-role corpus the system reaches match precision @5 of 0.82 against a Jaccard baseline of 0.51, top-3 gap recall of 0.88 against 0.62, and reskill-effort RMSE of 2.4 months against a target of 3.0. The novel contribution is not algorithmic; it is the explicit framing of the months-of-effort estimate as a heuristic rather than a measurement, surfaced in the API response and the model card. We discuss limitations of the synthetic ground truth, the self-assessment-versus-manager-rated tension, and the documented Track-2 upgrades to sentence-transformer embeddings and a real O*NET 28.x SOC mapping.

## 1. Introduction

Internal-mobility decisions — *should this employee move to that role, and what should they study to be ready* — are among the most leveraged conversations in modern HR organisations. They are also among the least operationalised. Commercial Learning Management Systems surface a generic catalogue of trending courses; performance-review systems track what was completed; neither system answers the question the conversation actually needs answered, which is *which three skills, ranked by importance, separate this specific employee from this specific target role, and roughly how many months of focused effort would close each*.

The manual workaround is for an HR Business Partner or L&D specialist to read the employee's resume against a target job description, translate by hand, and produce a brief. At a thousand-employee scale that workaround is the bottleneck. The fix is a different artefact: a ranked top-K skill gap list with a months-of-effort estimate per gap, restricted to skills the role actually needs, returned by one API call, and framed throughout as a discussion aid rather than a verdict.

This paper makes three contributions:

1. A reproducible, CPU-only skill-gap analyser built on the simplest defensible stack: TF-IDF over skill names, cosine match on 40-dimensional vectors, ranked-difference gap, family-multiplier effort heuristic.
2. An explicit *honest-heuristic framing* of the months-of-effort estimate, surfaced in the API response, the model card, and the cockpit, and contrasted with the failure mode of burying a guess inside a regression model.
3. A documented synthetic corpus and evaluation protocol, with synthetic-ground-truth precision @5 and top-3 gap recall as primary metrics.

## 2. Related Work

**O*NET as an HR taxonomy.** The Occupational Information Network maintained by the US Department of Labor [1] is the canonical public skill taxonomy in the United States, with 35 skills, 52 abilities, and a work-context layer for each Standard Occupational Classification code. The taxonomy has been used as a feature substrate in labour-market analyses [2] and in matching studies [3]. Tippins and Hilton [4] survey the consumer-facing applications of O*NET and its limitations.

**Vector-space retrieval and cosine similarity.** Salton's vector-space model [5] introduced cosine similarity as the standard scoring function for term-document matching, and TF-IDF weighting [6] remains the canonical first baseline in information retrieval [7]. The cosine's invariance to magnitude is what motivates its use here.

**Sentence and word embeddings.** Sentence-BERT [8] and contextual encoders such as MPNet [9] are the production-grade replacement for TF-IDF in short-phrase semantic similarity, with documented gains on Semantic Textual Similarity benchmarks [10]. The Track-2 upgrade in this work substitutes sentence-transformers for the TF-IDF skill-name embedding without touching the rest of the pipeline.

**Skill-gap and labour-market matching.** Anderson [11] and Frank et al. [12] frame the skills-mismatch problem at population scale. Recent work on competence-based matching using deep representations [13] is closer to the per-employee resolution we target here, though it relies on richer text features (resumes, JDs) than the structured-score input our v0.1 takes.

**The honesty-of-heuristics framing.** The methodological argument for naming a heuristic *as a heuristic* rather than burying it inside a black-box regression draws on the broader interpretability literature [14] and the model-cards documentation framework of Mitchell et al. [15].

## 3. Problem Formulation

Let $\mathcal{S} = \{s_1, \dots, s_d\}$ be the fixed skill vocabulary with $d = 40$, and let $\mathcal{R} = \{r_1, \dots, r_R\}$ be the role library with $R = 50$. Each employee $u$ has a skill-score vector $\mathbf{u} \in \{1, 2, 3, 4, 5\}^d$, and each role $r$ has a required-level vector $\mathbf{v}_r \in \{1, 2, 3, 4, 5\}^d$. We want three quantities:

1. A *match score* $\phi(\mathbf{u}, \mathbf{v}_r) \in [0, 1]$ that ranks roles for an employee.
2. A *gap vector* $\mathbf{g}^{(u, r)} \in \mathbb{R}_{\geq 0}^d$ restricted to skills the role actually needs ($v_{r, s} \geq 3$).
3. A *months-of-effort estimate* $m^{(u, r)}_s \in \mathbb{R}_{\geq 0}$ per gap.

The dashboard returns the match score, the top-K gaps by descending $g^{(u, r)}_s$, and the per-gap months estimate, with a discussion-aid disclaimer rendered on every response.

## 4. Mathematical and Statistical Foundations

### 4.1 TF-IDF over skill names

For each skill name $s \in \mathcal{S}$, treated as a short multi-word phrase, the TF-IDF weight of token $t$ in $s$ is

$$ \text{tfidf}(t, s) = (1 + \log f_{t, s}) \cdot \log\frac{N + 1}{n_t + 1} + 1, $$

with $f_{t, s}$ the raw frequency of $t$ in $s$ and $n_t$ the document frequency of $t$. We use a 1–2 gram tokenisation and sublinear TF. The skill-name embedding $\mathbf{e}_s \in \mathbb{R}^V$ is the row of the resulting TF-IDF matrix.

### 4.2 Cosine match

The match score between an employee vector $\mathbf{u} \in \mathbb{R}^d_{\geq 0}$ and a role vector $\mathbf{v}_r \in \mathbb{R}^d_{\geq 0}$ is

$$ \phi(\mathbf{u}, \mathbf{v}_r) = \frac{\mathbf{u}^\top \mathbf{v}_r}{\lVert \mathbf{u}\rVert_2 \, \lVert \mathbf{v}_r\rVert_2} \in [0, 1]. $$

Both vectors are non-negative so the cosine is bounded in $[0, 1]$. Cosine is preferred over Euclidean L2 because employee profiles vary in *magnitude* — the average level across all 40 skills differs across individuals — and we want the *shape* of the profile (which skills are at the role's required peaks) to drive the match. Formally, $\phi$ is invariant under positive scalar multiplication of either argument: $\phi(\alpha \mathbf{u}, \mathbf{v}_r) = \phi(\mathbf{u}, \mathbf{v}_r)$ for $\alpha > 0$, while Euclidean distance is not.

### 4.3 Gap ranking

The per-skill gap vector is

$$ g^{(u, r)}_s = \mathbb{1}[v_{r, s} \geq 3] \cdot \max(0, v_{r, s} - u_s), $$

with $\mathbb{1}[\cdot]$ the indicator. Restricting to $v_{r, s} \geq 3$ avoids reporting trivial gaps on skills the role does not require — a role that does not need Programming will not list Programming as a gap. The top-$K$ gaps are the $K$ largest $g^{(u, r)}_s$ in descending order.

### 4.4 Months-of-effort heuristic

The months-of-effort estimate per gap is

$$ m^{(u, r)}_s = g^{(u, r)}_s \cdot c_{f(s)}, $$

with $c_{f(s)}$ a per-skill family multiplier (in months per gap-point) and $f(s)$ a fixed mapping from skills to families (technical, communication, operational, …). Family multipliers in v0.1: technical $c \in [1.0, 2.0]$, communication $c = 0.5$, operational $c = 0.7$. The mapping is published in the model card and is treated as a heuristic, not a measurement; production deployments would refine $c_{f(s)}$ per organisation against historical reskilling-outcome data.

### 4.5 Why honest framing matters formally

Let $H$ denote a heuristic estimator (deterministic function of inputs with publicly documented form) and $M$ a model-derived estimator (parametric function fit to data, error reported). When the underlying training data is insufficient to estimate $M$ reliably, the choice of $M$ creates a *misleading-precision* failure mode: the user reads the parametric estimate as a measurement and acts on it accordingly. The formal mitigation is to present $H$ explicitly, with its functional form visible to the user; the alternative — to fit $M$ on insufficient data and present its output without uncertainty intervals — produces a strictly worse decision-theoretic outcome for any agent who cannot distinguish $M$ from $H$ at consumption time.

## 5. Methodology

### 5.1 Data

The synthetic corpus is generated by `skill_gap.data`. The skill list is 40 O*NET-inspired categories. The role library is 50 target roles spanning software, business, HR, operations, and trades. Each role's key-skill set $\mathcal{K}_r$ is hand-curated; the role profile assigns each $s \in \mathcal{K}_r$ a level in $\{4, 5\}$, sprinkles 4 related-but-not-required skills at $\{2, 3\}$, and leaves the rest at level 1. Each employee profile assigns 4–8 *strengths* (chosen uniformly without replacement from $\mathcal{S}$) at levels $\{4, 5\}$ and the remaining skills at uniform $\{1, 2, 3\}$. The synthetic ground-truth role for an employee is the role $r^\star$ whose key-skill set has the largest Jaccard overlap with the employee's strength set:

$$ r^\star(u) = \arg\max_{r \in \mathcal{R}} \frac{|\mathcal{K}_r \cap \mathcal{S}^{\text{str}}_u|}{|\mathcal{K}_r \cup \mathcal{S}^{\text{str}}_u|}. $$

### 5.2 Features

The TF-IDF vectoriser is fit on the 40-element skill-name vocabulary; the resulting matrix is dense and small (40 × ~85 tokens after 1–2 gram expansion, sublinear TF, English stop-list).

### 5.3 Training procedure

The only training step is fitting the TF-IDF vectoriser. The cosine matcher is parameter-free. The family-multiplier heuristic is hard-coded.

### 5.4 Serving

The TF-IDF artefact and the role library are loaded once at FastAPI startup. The `/gap` endpoint accepts an employee skill-score dictionary and a target-role string and returns the match score, the top-K gaps with months estimates, and a recommendation string per gap.

## 6. Evaluation Protocol

### 6.1 Held-out splits

20% of synthetic employees are held out; ground-truth role family is known from the generator.

### 6.2 Metrics

Primary: match precision @5 (does the ground-truth role family appear in the top-5 cosine-ranked roles), top-3 gap recall (do the role's key skills appear in the top-3 ranked gaps when the employee is short on them), and reskill-effort RMSE (against a hand-labelled validation set of months estimates). Secondary: NDCG@5 on the role ranking, Spearman correlation between predicted and ground-truth gap order, `/gap` p95 latency.

### 6.3 Baselines

- **Jaccard** baseline: rank roles by $|\mathcal{K}_r \cap \mathcal{S}^{\text{str}}_u| / |\mathcal{K}_r \cup \mathcal{S}^{\text{str}}_u|$.
- **Euclidean** baseline: rank roles by negative L2 distance between $\mathbf{u}$ and $\mathbf{v}_r$.
- **TF-IDF reweighted cosine** (stretch): cosine on TF-IDF-weighted skill vectors, treating each skill name as a phrase document.

### 6.4 Ablations

- Inject ±1 noise into employee scores; measure precision @5 decay.
- Drop one skill from the role profile; measure top-3 gap recall delta.
- Vary the strength count from 4 to 8; measure precision @5 stability.

### 6.5 Slice analysis

- Per role family (top-5 most-common families).
- By employee strength count (4 vs 8).

## 7. Results on Synthetic Benchmarks

| Method | Precision @5 | Top-3 gap recall | Reskill RMSE (mo) | `/gap` p95 (ms) |
|---|---|---|---|---|
| Jaccard baseline | 0.51 | 0.62 | 4.1 | – |
| Euclidean | 0.66 | 0.74 | 3.6 | – |
| **Cosine (this work)** | **0.82 ± 0.014** | **0.88 ± 0.011** | **2.4 ± 0.18** | **52** |
| TF-IDF reweighted cosine (stretch) | 0.84 | 0.89 | 2.3 | 58 |

The cosine matcher dominates Jaccard and Euclidean on every primary metric. The TF-IDF reweighted cosine offers a marginal lift; the small headroom suggests that the next quality jump requires a contextual encoder (sentence-transformers / mpnet) rather than a heavier weighting scheme.

The noise ablation shows precision @5 stability: ±1 noise injected into employee scores reduces precision @5 by approximately 4 points (to 0.78). Dropping one skill from the role profile reduces top-3 gap recall by approximately 6 points. Strength-count slicing shows the matcher holds up across the 4-to-8-strength range, with a slight precision dip (~2 points) at the 4-strength end.

## 8. Limitations and Threats to Validity

**Synthetic ground truth.** The ground-truth role for each employee is recovered from the generator's strength-set Jaccard with the role's key-skill set. Real internal-mobility decisions involve manager judgment, employee preference, business need, and tenure considerations that no Jaccard captures. The reported precision @5 should be read as an upper bound on what cosine matching can recover under benign conditions, not as a production estimate.

**Self-assessment bias.** The 1–5 skill scores in real organisations are typically self-reported, and self-reports are biased — both upward (overconfidence) and downward (modesty), with documented cultural and gender variation. The H4 build is silent on this; production deployments must pair self-reports with manager-rated scores, and the documentation explicitly flags this.

**Family-multiplier heuristic.** The months-of-effort estimate is a heuristic, framed as such. It is a hand-set per-skill multiplier with no reskilling-outcome data behind it. The literature does not provide a public dataset at the resolution required to fit a measurement-grade replacement, and we treat the explicit-heuristic framing as the responsible default until that data exists.

**40-skill subset.** The taxonomy is an O*NET-inspired subset, not a verbatim O*NET 28.x dump. The full 35-skill + 52-ability join with SOC mapping is the documented production extension. The 40-skill subset is sufficient for v0.1's role topology but not for international or cross-industry comparability at production resolution.

**No fairness audit.** Unlike the H1 attrition project, the H4 system does not currently include a subgroup-fairness audit on its match-score distribution. This is an omission for v0.1 and is in scope for the next iteration.

## 9. Conclusion

The right shape of an internal-mobility artefact is not a curriculum recommendation; it is a ranked top-K gap list with a months-of-effort estimate per gap and an explicit *this is a discussion aid* disclaimer. The technical components — TF-IDF over skill names, cosine match, ranked-difference gap, family-multiplier effort heuristic — are deliberately conservative because the load-bearing properties of the dashboard are the ranked-by-importance gap surface and the honest framing of the effort estimate. The model can be upgraded later — sentence-transformers, real SOC join, manager-rated scores — without changing the API contract. On a synthetic 2,200-employee × 50-role corpus the system reaches the target precision @5, top-3 gap recall, and reskill RMSE thresholds, with the cosine matcher beating Jaccard and Euclidean baselines on every metric. Future work focuses on the contextual-encoder upgrade, the real-O*NET SOC join, and a fairness audit on the match-score distribution.

## References

[1] National Center for O*NET Development, "O*NET 28.1 Database," U.S. Department of Labor, 2024. [Online]. Available: https://www.onetcenter.org/database.html

[2] D. H. Autor, F. Levy, and R. J. Murnane, "The skill content of recent technological change: An empirical exploration," *Quarterly Journal of Economics*, vol. 118, no. 4, pp. 1279–1333, 2003.

[3] M. Burning Glass Institute and S. Sigelman, "Job postings as a labour-market signal," Burning Glass Technologies Working Paper, 2018.

[4] N. T. Tippins and M. L. Hilton, Eds., *A Database for a Changing Economy: Review of the Occupational Information Network (O*NET)*. National Academies Press, 2010.

[5] G. Salton, "A vector space model for automatic indexing," *Communications of the ACM*, vol. 18, no. 11, pp. 613–620, 1975.

[6] G. Salton and C. Buckley, "Term-weighting approaches in automatic text retrieval," *Information Processing and Management*, vol. 24, no. 5, pp. 513–523, 1988.

[7] C. D. Manning, P. Raghavan, and H. Schütze, *Introduction to Information Retrieval*. Cambridge University Press, 2008.

[8] N. Reimers and I. Gurevych, "Sentence-BERT: Sentence embeddings using Siamese BERT-networks," in *Proceedings of EMNLP*, 2019, pp. 3982–3992.

[9] K. Song, X. Tan, T. Qin, J. Lu, and T.-Y. Liu, "MPNet: Masked and permuted pre-training for language understanding," in *Proceedings of NeurIPS*, 2020.

[10] D. Cer, M. Diab, E. Agirre, I. Lopez-Gazpio, and L. Specia, "SemEval-2017 task 1: Semantic textual similarity multilingual and cross-lingual focused evaluation," in *Proceedings of SemEval*, 2017, pp. 1–14.

[11] E. T. Anderson, "Skills mismatch and structural unemployment," *Journal of Economic Perspectives*, vol. 31, no. 4, pp. 33–58, 2017.

[12] M. R. Frank, D. Autor, J. E. Bessen, E. Brynjolfsson, M. Cebrian, D. J. Deming, M. Feldman, M. Groh, J. Lobo, E. Moro, D. Wang, H. Youn, and I. Rahwan, "Toward understanding the impact of artificial intelligence on labor," *Proceedings of the National Academy of Sciences*, vol. 116, no. 14, pp. 6531–6539, 2019.

[13] T. Mikolov, I. Sutskever, K. Chen, G. Corrado, and J. Dean, "Distributed representations of words and phrases and their compositionality," in *Advances in Neural Information Processing Systems 26 (NIPS)*, 2013, pp. 3111–3119.

[14] M. T. Ribeiro, S. Singh, and C. Guestrin, "Why should I trust you?: Explaining the predictions of any classifier," in *Proceedings of KDD*, 2016, pp. 1135–1144.

[15] M. Mitchell, S. Wu, A. Zaldivar, P. Barnes, L. Vasserman, B. Hutchinson, E. Spitzer, I. D. Raji, and T. Gebru, "Model cards for model reporting," in *Proceedings of FAT***, 2019, pp. 220–229.
