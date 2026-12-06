# Part 4 – RAG, User Interface and Web Analytics (IRWA Final Project)

Part 4 is the web application in the repository root (`web_app.py`, `myapp/`, `templates/`, `static/`).
This folder contains the report and the outputs of the reproducibility script.

## Contents
- `IRWA-2026-u233460-u232682-part-4.pdf`: Part 4 report.
- `results/` (created by `python scripts/evaluate_engine.py [--rag]` from the repository root):
  `timings.csv`, `validation_metrics.csv`, `rag_comparison.md`.

## How to run
See sections 1–4 of the main `README.md`: install the requirements, put the dataset in `data/`,
copy `.env.example` to `.env` with a Groq key, run `python web_app.py` and open http://127.0.0.1:8088.

## Where each requirement is implemented
| Requirement | Code |
|---|---|
| Search page, search action | `templates/index.html`, `templates/_search_form.html`, route `/search` in `web_app.py` |
| General `search` function | `SearchEngine.search()` in `myapp/search/search_engine.py` |
| Algorithms (AND, TF-IDF, BM25, own score, Word2Vec) | `myapp/search/algorithms.py` |
| Results page | `templates/results.html` |
| LLM summary (RAG) | `myapp/generation/rag.py`, route `/rag` (asynchronous), `/rag_compare` |
| Document details page | route `/doc_details`, `templates/doc_details.html` |
| Data collection (requests, clicks, sessions, queries, dwell time, user context) | `before_request` / `after_request` hooks and routes in `web_app.py`; `myapp/analytics/analytics_data.py` |
| Data model (star schema) | dataclasses `Fact*` / `Dim*` in `myapp/analytics/analytics_data.py` |
| Dashboard | route `/dashboard`, `templates/dashboard.html` |

## Team and delivery
Carla Royo Gómez (u233460) and Ingrid Sigró Alonso (u232682). Git tag: `IRWA-2026-part-4`.
