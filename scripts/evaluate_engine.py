"""
Part 4 - reproducibility and performance check of the web search engine.

Run from the repository root:
    python scripts/evaluate_engine.py            # metrics + timings
    python scripts/evaluate_engine.py --rag      # also baseline vs improved RAG (needs GROQ_API_KEY)

It writes to project_progress/part_4/results/:
    timings.csv          index build / cache load time and query latency per method
    validation_metrics.csv  P@10, R@10, AP@10, F1@10, RR@10, NDCG@10 per method and query
                         (same protocol as Parts 2-3: ranking restricted to the labelled products,
                         no de-duplication, no filters) -> must reproduce Table 9-10 of Part 3
    rag_comparison.md    answers of the baseline and the improved RAG for the example queries
"""
import argparse
import csv
import math
import os
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from myapp.search.algorithms import SearchIndex  # noqa: E402
from myapp.search.load_corpus import load_corpus  # noqa: E402
from myapp.search.search_engine import SearchEngine, SearchOptions  # noqa: E402

DATA = os.path.join(ROOT, "data", "fashion_products_dataset.json")
LABELS = os.path.join(ROOT, "data", "validation_labels.csv")
CACHE = os.path.join(ROOT, "data", "index_cache.pkl")
OUT = os.path.join(ROOT, "project_progress", "part_4", "results")
TEST_QUERIES = ["men polo shirt", "women printed kurta", "blue slim jeans", "women sweatshirt cotton",
                "men track pants"]
VALIDATION = {1: "women full sleeve sweatshirt cotton", 2: "men slim jeans blue"}
RAG_QUERIES = ["men slim jeans blue", "women printed kurta under 500", "men polo shirt 4 stars",
               "red velvet tuxedo", "asdfgh"]
K = 10


# ---- metrics (identical to the Part 3 notebook) ----
def precision_at_k(r, k): return sum(r[:k]) / k
def recall_at_k(r, tot, k): return 0.0 if tot == 0 else sum(r[:k]) / tot
def f1_at_k(r, tot, k):
    p, rc = precision_at_k(r, k), recall_at_k(r, tot, k)
    return 0.0 if p + rc == 0 else 2 * p * rc / (p + rc)
def ap_at_k(r, k):
    hits, ps = 0, []
    for i, rel in enumerate(r[:k], 1):
        if rel == 1:
            hits += 1
            ps.append(hits / i)
    return sum(ps) / hits if hits else 0.0
def rr_at_k(r, k):
    for i, rel in enumerate(r[:k], 1):
        if rel == 1:
            return 1 / i
    return 0.0
def dcg(g, k): return sum((2 ** x - 1) / math.log2(i + 2) for i, x in enumerate(g[:k]))
def ndcg_at_k(r, ideal, k):
    idcg = dcg(sorted(ideal, reverse=True), k)
    return 0.0 if idcg == 0 else dcg(r, k) / idcg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rag", action="store_true", help="also compare baseline and improved RAG")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    # ---------------- timings ----------------
    import json
    t0 = time.perf_counter()
    with open(DATA, encoding="utf-8") as f:
        raw = json.load(f)
    build = SearchIndex().build(raw)
    build_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    SearchIndex.load_or_build(DATA, CACHE)          # creates the cache if it does not exist
    t0 = time.perf_counter()
    SearchIndex.load_or_build(DATA, CACHE)
    load_s = time.perf_counter() - t0
    corpus = load_corpus(DATA)
    engine = SearchEngine(DATA, CACHE, enable_word2vec=os.getenv("ENABLE_WORD2VEC", "").lower() in ("1", "true"))
    print(f"Index: {build.N} docs, {len(build.index)} terms. Build {build_s:.2f}s, cache load {load_s:.2f}s")

    rows = [{"measure": "index_build_s", "method": "-", "value": round(build_s, 3)},
            {"measure": "index_cache_load_s", "method": "-", "value": round(load_s, 3)}]
    for m in engine.methods:
        cold, warm = [], []
        for q in TEST_QUERIES + list(VALIDATION.values()):
            engine._cache.clear()
            r = engine.search(q, 0, corpus, SearchOptions(method=m))
            cold.append(r.elapsed_ms)
            r = engine.search(q, 0, corpus, SearchOptions(method=m))
            warm.append(r.elapsed_ms)
        rows.append({"measure": "query_ms_mean_cold", "method": m, "value": round(statistics.mean(cold), 2)})
        rows.append({"measure": "query_ms_max_cold", "method": m, "value": round(max(cold), 2)})
        rows.append({"measure": "query_ms_mean_cached", "method": m, "value": round(statistics.mean(warm), 3)})
    with open(os.path.join(OUT, "timings.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["measure", "method", "value"])
        w.writeheader(); w.writerows(rows)
    for r in rows:
        print(f"  {r['measure']:22s} {r['method']:9s} {r['value']}")

    # ---------------- validation metrics (Part 3 protocol) ----------------
    labels = {}
    with open(LABELS) as f:
        for row in csv.DictReader(f):
            labels.setdefault(int(row["query_id"]), {})[row["pid"]] = int(row["labels"])
    out = []
    for m in engine.methods:
        per = {}
        for qid, q in VALIDATION.items():
            rel = labels[qid]
            ranked = engine.ranked_pids(q, SearchOptions(method=m, dedup=False))
            r = [rel[p] for p in ranked if p in rel]
            tot = sum(rel.values())
            per[qid] = {"P@10": precision_at_k(r, K), "R@10": recall_at_k(r, tot, K), "AP@10": ap_at_k(r, K),
                        "F1@10": f1_at_k(r, tot, K), "RR@10": rr_at_k(r, K),
                        "NDCG@10": ndcg_at_k(r, list(rel.values()), K)}
            out.append({"method": m, "query": qid, **{k: round(v, 3) for k, v in per[qid].items()}})
        out.append({"method": m, "query": "mean (MAP/MRR)",
                    **{k: round((per[1][k] + per[2][k]) / 2, 3) for k in per[1]}})
    with open(os.path.join(OUT, "validation_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)
    print("\nValidation metrics (K=10):")
    for r in out:
        print("  ", r)

    # ---------------- RAG comparison ----------------
    if args.rag:
        from myapp.generation.rag import RAGGenerator

        from myapp.search.search_engine import terms_presence

        def search_meta(resp, opts):
            meta = {"mode": resp.mode, "terms": resp.terms, "matched_terms": resp.matched_terms,
                    "missing_terms": resp.missing_terms, "total": resp.total,
                    "filters": opts.active_filters()}
            if resp.mode == "partial":
                meta.update(terms_presence(engine.index, resp))
            return meta
        gen = RAGGenerator()
        lines = ["# Baseline vs improved RAG\n"]
        for q in RAG_QUERIES:
            opts = SearchOptions(dedup=False)
            resp = engine.search(q, 0, corpus, opts, page_size=30)
            docs = [corpus[x.pid] for x in resp.results]
            t0 = time.perf_counter()
            base = gen.generate_response(q, resp.results[:20])
            base_ms = (time.perf_counter() - t0) * 1000
            imp = gen.generate_improved(q, docs, search_meta(resp, opts))
            lines += [f"## Query: `{q}`", f"Retrieval: mode `{resp.mode}`, {resp.total} products, "
                      f"constraints {resp.constraints}\n",
                      f"### Baseline ({base_ms:.0f} ms)\n", base, "",
                      f"### Improved ({imp.latency_ms:.0f} ms, outcome `{imp.outcome}`)\n", imp.text, ""]
            if imp.rejected_text:
                lines += ["#### LLM answer rejected by the validation\n", imp.rejected_text, ""]
            print(f"RAG {q!r}: improved outcome={imp.outcome}")
        with open(os.path.join(OUT, "rag_comparison.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines))
    print("\nResults written to", OUT)


if __name__ == "__main__":
    main()
