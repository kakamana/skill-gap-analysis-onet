# Data Sources — H4 Skill Gap Analysis

## Primary
| # | Source | Use | License |
|---|--------|-----|---------|
| 1 | Synthetic generator (`src/skill_gap/data.py`) | Employee + role skill profiles | MIT |

## Secondary / reference
| Source | URL | Use |
|--------|-----|-----|
| O*NET 28.1 — Skills | https://www.onetcenter.org/database.html | Skill name inspiration; production join target |
| O*NET 28.1 — Abilities | https://www.onetcenter.org/database.html | Production extension |
| ESCO (European Skills) | https://esco.ec.europa.eu/ | EU-equivalent taxonomy |
| Sentence-Transformers | https://www.sbert.net/ | Production embedding upgrade |

## Real-world drop-in
The pipeline accepts any HRIS export matching the schema in `data/data_card.md`. Replace the generator with your own loader.

## Attribution
If you reuse the schema or skill list, please cite this repo and the O*NET database.
