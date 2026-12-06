"""
Indexing and ranking algorithms of the search engine (Parts 2 and 3, adapted to the web app).

Contents
--------
* ``SearchIndex``: inverted index (term -> {pid: tf}) built with the Part 1 pre-processing,
  plus the per-document statistics needed by the rankers (length, TF-IDF norm, title terms,
  numeric metadata). It can be saved to / loaded from a pickle cache so the web server
  starts in a few seconds instead of re-processing the 28.080 products every time.
* Conjunctive retrieval (``search_and``) exactly as in Parts 2-3, and a *partial-match*
  fallback (``search_partial``) used only when the AND query returns nothing.
* Four rankers with the same formulas and parameters as the Part 3 notebook:
  ``tfidf`` (TF-IDF + cosine), ``bm25`` (Okapi BM25), ``custom`` (our own score) and
  ``word2vec`` (average Word2Vec + cosine; optional, needs gensim).
* ``parse_query``: extracts price / rating constraints written in natural language
  ("jeans under 800", "kurta 4 stars") so they act as filters instead of AND terms.
"""
import json
import math
import os
import pickle
import re
import time
from collections import Counter, defaultdict

from myapp.search.preprocessing import (
    preprocess_text, product_details_to_text,
    parse_price, parse_discount, parse_rating, parse_bool,
)

INDEX_VERSION = 3  # bump when the index structure changes, to invalidate old caches

# ---- Ranking parameters (identical to Part 3) ----
K1, B = 1.2, 0.75
CUSTOM_WEIGHTS = {"text": 0.60, "title": 0.20, "rating": 0.15, "discount": 0.05}
OUT_OF_STOCK_FACTOR = 0.5
METHODS = {
    "custom": "Our score (BM25 + title + rating + discount, stock penalty)",
    "bm25": "BM25 (k1=1.2, b=0.75)",
    "tfidf": "TF-IDF + cosine similarity",
    "word2vec": "Word2Vec + cosine similarity",
}


# --------------------------------------------------------------------------------------
# Query understanding
# --------------------------------------------------------------------------------------
_NUM = r"(?:rs\.?|inr|₹)?\s*(\d[\d,]*(?:\.\d+)?)"
_PATTERNS = [
    ("between", re.compile(r"\bbetween\s*" + _NUM + r"\s*(?:and|to|-)\s*" + _NUM, re.I)),
    ("max_price", re.compile(r"\b(?:under|below|less than|cheaper than|up ?to|max(?:imum)?|within|<)\s*" + _NUM, re.I)),
    ("min_price", re.compile(r"\b(?:over|above|more than|min(?:imum)?|>)\s*" + _NUM, re.I)),
    ("min_rating", re.compile(r"\b(\d(?:\.\d)?)\s*\+?\s*stars?\b", re.I)),
]


def parse_query(query: str):
    """Split a free-text query into (text part, constraints dict).

    >>> parse_query("men slim jeans under 800")
    ('men slim jeans', {'max_price': 800.0})
    """
    constraints = {}
    text = query or ""
    for name, pattern in _PATTERNS:
        m = pattern.search(text)
        if not m:
            continue
        if name == "between":
            lo, hi = sorted([float(m.group(1).replace(",", "")), float(m.group(2).replace(",", ""))])
            constraints["min_price"], constraints["max_price"] = lo, hi
        elif name == "min_rating":
            constraints["min_rating"] = min(5.0, float(m.group(1)))
        else:
            constraints.setdefault(name, float(m.group(1).replace(",", "")))
        text = (text[:m.start()] + " " + text[m.end():])
    return re.sub(r"\s+", " ", text).strip(), constraints


# --------------------------------------------------------------------------------------
# Index
# --------------------------------------------------------------------------------------
class SearchIndex:
    """Inverted index + document statistics + rankers."""

    def __init__(self):
        self.index = defaultdict(dict)   # term -> {pid: raw tf}
        self.doc_len = {}                # pid -> number of tokens (title + description + details)
        self.doc_tokens = {}             # pid -> token list (Word2Vec training corpus)
        self.title_terms = {}            # pid -> set of title terms
        self.numeric = {}                # pid -> {rating, discount, price, actual_price, out_of_stock}
        self.labels = {}                 # pid -> {brand, sub_category, title} (for de-duplication)
        self.N = 0
        self.avgdl = 0.0
        self.mean_rating = 3.0
        self.tfidf_norm = {}
        self.w2v = None                  # gensim KeyedVectors (optional)
        self._doc_vec = {}
        self.build_seconds = None

    # ---------------- construction ----------------
    def build(self, raw_docs: list):
        """Index a list of raw product dictionaries (the JSON file of the dataset)."""
        t0 = time.time()
        for raw in raw_docs:
            pid = raw["pid"]
            title_t = preprocess_text(raw.get("title"))
            tokens = (title_t
                      + preprocess_text(raw.get("description"))
                      + preprocess_text(product_details_to_text(raw.get("product_details"))))
            for term, count in Counter(tokens).items():
                self.index[term][pid] = count
            self.doc_len[pid] = len(tokens)
            self.doc_tokens[pid] = tokens
            self.title_terms[pid] = set(title_t)
            self.numeric[pid] = {
                "rating": parse_rating(raw.get("average_rating")),
                "discount": parse_discount(raw.get("discount")),
                "price": parse_price(raw.get("selling_price")),
                "actual_price": parse_price(raw.get("actual_price")),
                "out_of_stock": bool(parse_bool(raw.get("out_of_stock"))),
            }
            self.labels[pid] = {
                "title": (raw.get("title") or "").strip().lower(),
                "brand": (raw.get("brand") or "").strip().lower(),
                "sub_category": (raw.get("sub_category") or "").strip(),
            }
        self.index = dict(self.index)
        self.N = len(self.doc_len)
        self.avgdl = sum(self.doc_len.values()) / max(1, self.N)
        ratings = [v["rating"] for v in self.numeric.values() if v["rating"] is not None]
        self.mean_rating = sum(ratings) / len(ratings) if ratings else 3.0
        # Pre-computed norm of every document's TF-IDF vector (over all its terms), Part 3.
        sq = defaultdict(float)
        for term, postings in self.index.items():
            w_idf = self.idf(term)
            for pid, tf in postings.items():
                sq[pid] += ((1 + math.log(tf)) * w_idf) ** 2
        self.tfidf_norm = {pid: (math.sqrt(sq[pid]) or 1.0) for pid in self.doc_len}
        self.build_seconds = time.time() - t0
        return self

    @classmethod
    def load_or_build(cls, data_path: str, cache_path: str = None):
        """Load the pickled index if it matches the data file, otherwise build and save it."""
        stat = os.stat(data_path)
        signature = (INDEX_VERSION, stat.st_size, int(stat.st_mtime))
        if cache_path and os.path.exists(cache_path):
            try:
                t0 = time.time()
                with open(cache_path, "rb") as f:
                    saved_sig, obj = pickle.load(f)
                if saved_sig == signature:
                    obj.load_seconds = time.time() - t0
                    print(f"[index] loaded from cache {cache_path} in {obj.load_seconds:.1f}s")
                    return obj
                print("[index] cache is outdated, rebuilding")
            except Exception as e:  # corrupt / incompatible cache -> rebuild
                print("[index] could not read cache:", e)
        with open(data_path, encoding="utf-8") as f:
            raw_docs = json.load(f)
        obj = cls().build(raw_docs)
        obj.load_seconds = None
        print(f"[index] built {obj.N} documents, {len(obj.index)} terms in {obj.build_seconds:.1f}s")
        if cache_path:
            try:
                w2v, obj.w2v = obj.w2v, None
                with open(cache_path, "wb") as f:
                    pickle.dump((signature, obj), f, protocol=pickle.HIGHEST_PROTOCOL)
                obj.w2v = w2v
            except Exception as e:
                print("[index] could not write cache:", e)
        return obj

    # ---------------- statistics ----------------
    def idf(self, term):
        df_t = len(self.index.get(term, {}))
        return math.log(self.N / df_t) if df_t else 0.0

    def bm25_idf(self, term):
        df_t = len(self.index.get(term, {}))
        return math.log(1 + (self.N - df_t + 0.5) / (df_t + 0.5)) if df_t else 0.0

    # ---------------- retrieval ----------------
    @staticmethod
    def query_terms(text):
        """Unique pre-processed query terms, in order."""
        return list(dict.fromkeys(preprocess_text(text)))

    def search_and(self, terms):
        """Pids that contain ALL the terms (conjunctive query). Intersects the shortest lists first."""
        if not terms:
            return set()
        postings = [self.index.get(t) for t in terms]
        if any(not p for p in postings):
            return set()  # a term that does not occur anywhere: no document can match
        postings.sort(key=len)
        result = set(postings[0])
        for p in postings[1:]:
            result.intersection_update(p.keys())
            if not result:
                break
        return result

    def search_partial(self, terms):
        """Fallback used only when the AND query is empty: products that contain the largest
        possible number of query terms. Returns (pids, matched_count)."""
        known = [t for t in terms if t in self.index]
        if not known:
            return set(), 0
        coverage = Counter()
        for t in known:
            coverage.update(self.index[t].keys())
        best = max(coverage.values())
        return {pid for pid, c in coverage.items() if c == best}, best

    # ---------------- rankers ----------------
    def rank_tfidf(self, terms, candidates, query_counts=None):
        q_tf = query_counts or Counter(terms)
        q_w = {t: c * self.idf(t) for t, c in q_tf.items() if t in self.index}
        q_norm = math.sqrt(sum(w * w for w in q_w.values())) or 1.0
        scores = {}
        for pid in candidates:
            dot = 0.0
            for t, w in q_w.items():
                tf = self.index[t].get(pid)
                if tf:
                    dot += w * (1 + math.log(tf)) * self.idf(t)
            scores[pid] = dot / (q_norm * self.tfidf_norm[pid])
        return scores

    def rank_bm25(self, terms, candidates, k1=K1, b=B):
        idfs = {t: self.bm25_idf(t) for t in terms}
        scores = {}
        for pid in candidates:
            norm = k1 * (1 - b + b * self.doc_len[pid] / self.avgdl)
            s = 0.0
            for t in terms:
                tf = self.index.get(t, {}).get(pid)
                if tf:
                    s += idfs[t] * tf * (k1 + 1) / (tf + norm)
            scores[pid] = s
        return scores

    def rank_custom(self, terms, candidates, weights=None, oos_factor=OUT_OF_STOCK_FACTOR):
        """Our own score (Part 3, Section 4.4):
        stock * (0.60 BM25/max + 0.20 title coverage + 0.15 rating/5 + 0.05 discount/100)."""
        w = weights or CUSTOM_WEIGHTS
        bm = self.rank_bm25(terms, candidates)
        bm_max = max(bm.values()) if bm else 1.0
        bm_max = bm_max or 1.0
        scores = {}
        for pid in candidates:
            meta = self.numeric[pid]
            title_cov = sum(t in self.title_terms[pid] for t in terms) / len(terms)
            rating = meta["rating"] if meta["rating"] is not None else self.mean_rating
            discount = meta["discount"] if meta["discount"] is not None else 0.0
            s = (w["text"] * bm[pid] / bm_max
                 + w["title"] * title_cov
                 + w["rating"] * rating / 5.0
                 + w["discount"] * min(discount, 100.0) / 100.0)
            scores[pid] = s * (oos_factor if meta["out_of_stock"] else 1.0)
        return scores

    # ---------------- Word2Vec (optional) ----------------
    def enable_word2vec(self, model_path=None, seed=42):
        """Train (or load) the Part 3 Word2Vec model. Needs `pip install gensim`."""
        try:
            from gensim.models import Word2Vec, KeyedVectors
        except ImportError:
            print("[word2vec] gensim is not installed -> Word2Vec ranking disabled")
            return False
        t0 = time.time()
        if model_path and os.path.exists(model_path):
            self.w2v = KeyedVectors.load(model_path)
        else:
            model = Word2Vec(sentences=list(self.doc_tokens.values()), vector_size=100, window=5,
                             min_count=2, sg=1, epochs=15, workers=1, seed=seed)
            self.w2v = model.wv
            if model_path:
                self.w2v.save(model_path)
        print(f"[word2vec] ready ({len(self.w2v.key_to_index)} terms) in {time.time() - t0:.1f}s")
        return True

    def _text_vector(self, tokens):
        import numpy as np
        vecs = [self.w2v[t] for t in tokens if t in self.w2v.key_to_index]
        return np.mean(vecs, axis=0) if vecs else None

    def rank_word2vec(self, terms, candidates, query_tokens=None):
        import numpy as np
        if self.w2v is None:
            raise RuntimeError("Word2Vec is not enabled")
        q = self._text_vector(query_tokens or terms)
        scores = {}
        for pid in candidates:
            if pid not in self._doc_vec:
                self._doc_vec[pid] = self._text_vector(self.doc_tokens[pid])
            d = self._doc_vec[pid]
            if q is None or d is None:
                scores[pid] = 0.0
            else:
                den = float(np.linalg.norm(q) * np.linalg.norm(d))
                scores[pid] = float(np.dot(q, d) / den) if den else 0.0
        return scores

    @property
    def available_methods(self):
        return {k: v for k, v in METHODS.items() if k != "word2vec" or self.w2v is not None}

    def rank(self, method, terms, candidates, query_text=""):
        """Dispatch to a ranker and return [(pid, score)] sorted best first (ties: pid)."""
        if method == "tfidf":
            scores = self.rank_tfidf(terms, candidates, Counter(preprocess_text(query_text)) or None)
        elif method == "bm25":
            scores = self.rank_bm25(terms, candidates)
        elif method == "word2vec" and self.w2v is not None:
            scores = self.rank_word2vec(terms, candidates, preprocess_text(query_text))
        else:
            scores = self.rank_custom(terms, candidates)
        return sorted(scores.items(), key=lambda x: (-x[1], x[0]))
