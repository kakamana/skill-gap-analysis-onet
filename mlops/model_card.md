# Model Card — Skill Gap Cosine Matcher

## Intended use
Decision-aid for L&D and HRBPs: surface ranked skill gaps between an employee's current profile and a target role, with months-of-effort heuristics. Never used as the basis for individual evaluation, promotion, or termination.

## Training data
Synthetic O*NET-inspired profiles (≥ 2,200 employees + 50 roles, 40 skills each). See `data/data_card.md`.

## Model family
- TF-IDF over skill names (artefact only; not a parameterised model)
- Cosine similarity for role match
- Heuristic per-skill effort multiplier for months-to-close

## Metrics (held-out test, to be filled)
| Metric | Target |
|--------|--------|
| Precision @5 | ≥ 0.80 |
| Top-3 gap recall | ≥ 0.85 |
| Reskill effort RMSE (mo) | < 3.0 |
| `/gap` p95 latency | < 70 ms |

## Limitations
- Skill list is *inspired by* O*NET, not a verbatim 28.1 join.
- Effort estimates are heuristic; not measured outcomes.
- Self-assessment scoring bias is not corrected for.

## Ethical considerations
- Disclaimer in every API response and on the UI.
- Recommended workflow: paired with manager-rated scores in a 1:1 conversation.
- No persistence of employee skill scores server-side.

## Retraining
- The matcher is parameter-free. The role library refreshes quarterly.

## Ownership
- On-call DS: Asad
- Runbook: `mlops/runbook.md` (TBD)
