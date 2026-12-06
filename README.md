# IRWA Final Project 2026 – Fashion search engine with RAG and web analytics

Carla Royo Gómez (u233460) · Ingrid Sigró Alonso (u232682)
Repository: https://github.com/Moca-15/irwa-26 · Tags: `IRWA-2026-part-1` … `IRWA-2026-part-4`

A search engine over an e-commerce fashion catalogue (28.080 products) built in four parts:
text processing and EDA (Part 1), inverted index and evaluation (Part 2), ranking (Part 3), and a
Flask web application with an LLM summary of the results (RAG) and web analytics (Part 4).

---
## Project structure

```
irwa-26/
├── web_app.py                  # Flask application (routes, tracking hooks)            [Part 4]
├── myapp/
│   ├── search/
│   │   ├── preprocessing.py    # Part 1 pipeline: tokenize, stop words, Porter stemming, parsers
│   │   ├── algorithms.py       # inverted index, AND search, TF-IDF, BM25, own score, Word2Vec
│   │   ├── search_engine.py    # SearchEngine.search(): query parsing, filters, ranking, dedup, pages
│   │   ├── objects.py          # Document / ResultItem models
│   │   └── load_corpus.py      # JSON -> {pid: Document}
│   ├── generation/rag.py       # baseline RAG + improved RAG (Groq API)
│   └── analytics/analytics_data.py  # star-schema analytics store + dashboard indicators
├── templates/                  # Jinja2 pages (search, results, details, dashboard, stats, RAG compare)
├── static/                     # CSS, logo
├── scripts/evaluate_engine.py  # reproducibility: timings, validation metrics, RAG comparison
├── project_progress/part_1..4  # notebooks, reports (PDF) and README of every part
├── data/                       # dataset + caches (NOT committed, see .gitignore)
├── .env.example                # template of the configuration file
└── requirements.txt
```

---
## 1. Installation (first time only)

Python 3.10–3.12 is recommended.

```bash
git clone https://github.com/Moca-15/irwa-26.git
cd irwa-26
python -m venv irwa_venv
source irwa_venv/bin/activate          # Windows: irwa_venv\Scripts\activate
pip install -r requirements.txt
pip install gensim                     # optional, only for the Word2Vec ranking
```

## 2. Data and configuration

1. Copy `fashion_products_dataset.json` and `validation_labels.csv` into the `data/` folder
   (they are not in the repository because of their size).
2. Create the configuration file and add your Groq key (free at https://console.groq.com/keys):
   ```bash
   cp .env.example .env        # Windows: copy .env.example .env
   ```
   Edit `.env` and set `GROQ_API_KEY`. Without a key the application works, and the summary box
   shows an automatic (non-LLM) summary instead.

`.env` options:

| Variable | Default | Effect |
|---|---|---|
| `GROQ_API_KEY`, `GROQ_MODEL` | – , `openai/gpt-oss-20b` | LLM used by the RAG summary |
| `ENABLE_WORD2VEC` | `False` | `True` adds the Word2Vec + cosine ranking (trains once, then cached in `data/word2vec.kv`) |
| `ENABLE_GEOIP` | `False` | `True` looks up country / city of public IPs (ip-api.com) |
| `ANALYTICS_FILE` | empty | e.g. `data/analytics_store.json`: analytics are also saved to that JSON file and reloaded at start-up |
| `DEBUG` | `False` | Flask debug mode (keep it off when measuring times) |

## 3. Run the web application

```bash
python web_app.py
```
Open http://127.0.0.1:8088. The first start builds the inverted index and saves it in
`data/index_cache.pkl`; later starts load it in a fraction of a second (the cache is rebuilt
automatically if the dataset changes).

| Page | URL | What it does |
|---|---|---|
| Search | `/` | search box, example queries, advanced options |
| Results | `/search?q=...` | ranked results, AI summary, filters, pagination |
| Product details | `/doc_details?pid=...` | every field of the product, similar products |
| Dashboard | `/dashboard` | web analytics: KPIs, charts and tables |
| Stats | `/stats` | clicked documents |
| RAG comparison | `/rag_compare?q=...` | baseline RAG vs improved RAG on the same results |
| Export | `/analytics/export` | all analytics tables as JSON |
| JSON API | `/api/search?q=...&method=bm25` | results as JSON |

### Selecting the ranking algorithm and the options
In the search page open **Advanced options** (or add the parameters to the URL):

| Parameter | Values | Default |
|---|---|---|
| `method` | `custom` (our score), `bm25`, `tfidf`, `word2vec` (if enabled) | `custom` |
| `sort` | `relevance`, `price_asc`, `price_desc`, `rating`, `discount` | `relevance` |
| `in_stock` | `1` = only products in stock | off |
| `min_price`, `max_price` | rupees | – |
| `min_rating` | `3`, `3.5`, `4`, `4.5` | – |
| `sub_category` | e.g. `Bottomwear` | all |
| `dedup` | `1` group near-duplicates (same title, brand and price), `0` show all | `1` |

Example: `http://127.0.0.1:8088/search?q=men+slim+jeans+blue&method=bm25&in_stock=1&max_price=900`

Price and rating limits can also be typed in the query: *"jeans under 800"*, *"kurta between 400 and 700"*,
*"polo shirt 4 stars"*. The other words are searched with AND semantics (every word must appear in
the product). If no product contains all the words, the page says so and shows the products that
contain the most words.

Ranking parameters are constants in `myapp/search/algorithms.py`: `K1`, `B` (BM25), `CUSTOM_WEIGHTS`,
`OUT_OF_STOCK_FACTOR` (own score). They are the Part 3 values.

## 4. Reproduce the evaluation and the timings

```bash
python scripts/evaluate_engine.py          # timings + validation metrics
python scripts/evaluate_engine.py --rag    # + baseline vs improved RAG answers (needs GROQ_API_KEY)
```
Results are written to `project_progress/part_4/results/`. The validation metrics use the protocol
of Parts 2–3 and reproduce Table 9 of the Part 3 report.

## 5. Parts 1–3 (notebooks)
Each folder `project_progress/part_N/` contains the notebook, the report and a README with the steps.
In short: put the data files in `data/`, install the packages listed in that README and run the
notebook from top to bottom.

## 6. Use of AI tools
We used an AI assistant to review the reports and to help draft and debug parts of the code.
Every member of the team ran the code, checked the results and can explain every function.

## Attribution
Template adapted from [IRWA Template 2021](https://github.com/irwa-labs/search-engine-web-app) and
https://github.com/trokhymovych/irwa-search-engine.
