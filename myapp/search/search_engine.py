"""
Search engine used by the web application (Part 4).

``SearchEngine.search`` is the single entry point called by the Flask route. Pipeline:

1. Query understanding: price / rating constraints are extracted from the text
   ("jeans under 800") and become filters (``parse_query``).
2. Retrieval: conjunctive AND query over the inverted index (Parts 2-3). If no product
   contains all the terms, a partial-match fallback returns the products that contain the
   most terms and the page says so explicitly.
3. Filters chosen by the user (in stock, price range, minimum rating, sub-category).
4. Ranking with the selected method (default: our own score from Part 3).
5. Optional collapsing of near-duplicate products (same title, brand and price).
6. Optional re-sorting by price / rating / discount, and pagination.

Results of steps 1-5 are cached per (query, options), so moving between pages or coming
back from a product page does not recompute anything.
"""
import html
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import List, Optional

from myapp.search.algorithms import SearchIndex, parse_query
from myapp.search.objects import Document, ResultItem
from myapp.search.preprocessing import stem, tokenize, remove_stopwords

SORT_OPTIONS = {
    "relevance": "Relevance",
    "price_asc": "Price: low to high",
    "price_desc": "Price: high to low",
    "rating": "Rating",
    "discount": "Discount",
}


@dataclass
class SearchOptions:
    method: str = "custom"
    sort: str = "relevance"
    in_stock: bool = False
    min_price: Optional[float] = None
    max_price: Optional[float] = None
    min_rating: Optional[float] = None
    sub_category: Optional[str] = None
    dedup: bool = True

    def key(self):
        return (self.method, self.sort, self.in_stock, self.min_price, self.max_price,
                self.min_rating, self.sub_category, self.dedup)

    def active_filters(self):
        out = {}
        for k in ("in_stock", "min_price", "max_price", "min_rating", "sub_category"):
            v = getattr(self, k)
            if v not in (None, False, ""):
                out[k] = v
        return out


@dataclass
class SearchResponse:
    query: str
    text_query: str
    terms: List[str]
    mode: str                      # "and" | "partial" | "empty"
    matched_terms: int
    total: int                     # results after filters and de-duplication
    total_before_filters: int
    results: List[ResultItem]      # current page
    page: int
    page_size: int
    elapsed_ms: float
    method: str
    constraints: dict = field(default_factory=dict)
    missing_terms: List[str] = field(default_factory=list)
    from_cache: bool = False

    @property
    def n_pages(self):
        return max(1, -(-self.total // self.page_size))


def terms_presence(index, resp):
    """For each result of the page: the query words it contains (readable words, not stems).
    Returns {"term_words": {stem: word}, "terms_in": {pid: [stems present]}}."""
    words = {}
    for w in remove_stopwords(tokenize(resp.text_query)):
        words.setdefault(stem(w), w)
    terms_in = {r.pid: [t for t in resp.terms if r.pid in index.index.get(t, {})] for r in resp.results}
    return {"term_words": words, "terms_in": terms_in}


class SearchEngine:
    """Class that implements the search engine logic."""

    def __init__(self, data_path, cache_path=None, enable_word2vec=False, w2v_path=None,
                 cache_size=256):
        self.index = SearchIndex.load_or_build(data_path, cache_path)
        if enable_word2vec:
            self.index.enable_word2vec(w2v_path)
        self._cache = OrderedDict()
        self._cache_size = cache_size

    @property
    def methods(self):
        return self.index.available_methods

    # ------------------------------------------------------------------
    def _ranked(self, query, opts: SearchOptions):
        """Steps 1-5 of the pipeline; returns the full ranked list and metadata (cached)."""
        key = (query.strip().lower(), opts.key())
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key], True

        idx = self.index
        text_query, constraints = parse_query(query)
        # constraints typed in the query fill the filters the user did not set explicitly
        for name in ("min_price", "max_price", "min_rating"):
            if constraints.get(name) is not None and getattr(opts, name) is None:
                setattr(opts, name, constraints[name])

        terms = idx.query_terms(text_query)
        missing = [t for t in terms if t not in idx.index]
        mode, matched = "and", len(terms)
        candidates = idx.search_and(terms)
        if not candidates and len(terms) > 1:
            candidates, matched = idx.search_partial(terms)
            mode = "partial" if candidates else "empty"
        elif not candidates:
            mode, matched = "empty", 0
        total_before = len(candidates)

        # user filters (hard filters: the user asked for them explicitly)
        def keep(pid):
            m = idx.numeric[pid]
            if opts.in_stock and m["out_of_stock"]:
                return False
            if opts.min_price is not None and (m["price"] is None or m["price"] < opts.min_price):
                return False
            if opts.max_price is not None and (m["price"] is None or m["price"] > opts.max_price):
                return False
            if opts.min_rating is not None and (m["rating"] is None or m["rating"] < opts.min_rating):
                return False
            if opts.sub_category and idx.labels[pid]["sub_category"] != opts.sub_category:
                return False
            return True

        candidates = [pid for pid in candidates if keep(pid)]
        # only the matched terms are used for scoring in partial mode
        score_terms = [t for t in terms if t in idx.index]
        ranked = idx.rank(opts.method, score_terms, candidates, text_query) if candidates else []

        # collapse near-duplicates: same title + brand + price -> keep the best ranked one
        variants = {}
        if opts.dedup:
            seen, collapsed = {}, []
            for pid, score in ranked:
                lab, num = idx.labels[pid], idx.numeric[pid]
                k = (lab["title"], lab["brand"], num["price"])
                if k in seen:
                    variants[seen[k]] += 1
                    continue
                seen[k] = pid
                variants[pid] = 1
                collapsed.append((pid, score))
            ranked = collapsed

        position = {pid: i for i, (pid, _) in enumerate(ranked, start=1)}
        if opts.sort != "relevance":
            def val(pid, f):
                v = idx.numeric[pid][f]
                return v if v is not None else float("-inf")
            if opts.sort == "price_asc":
                ranked = sorted(ranked, key=lambda x: (idx.numeric[x[0]]["price"] or float("inf"), position[x[0]]))
            elif opts.sort == "price_desc":
                ranked = sorted(ranked, key=lambda x: (-val(x[0], "price"), position[x[0]]))
            elif opts.sort == "rating":
                ranked = sorted(ranked, key=lambda x: (-val(x[0], "rating"), position[x[0]]))
            elif opts.sort == "discount":
                ranked = sorted(ranked, key=lambda x: (-val(x[0], "discount"), position[x[0]]))

        data = dict(text_query=text_query, terms=terms, missing=missing, mode=mode,
                    matched=matched, ranked=ranked, variants=variants,
                    total_before=total_before, constraints=constraints)
        self._cache[key] = data
        if len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return data, False

    # ------------------------------------------------------------------
    def search(self, search_query, search_id, corpus, options: SearchOptions = None,
               page: int = 1, page_size: int = 20) -> SearchResponse:
        """Search ``corpus`` for ``search_query`` and return one page of results.

        :param search_query: free text typed by the user
        :param search_id: id of the query in the analytics tables (added to result links)
        :param corpus: dict pid -> Document (used to build the result records)
        :param options: ranking method, filters, sort and de-duplication (SearchOptions)
        :param page: 1-based page number; ``page_size`` results per page
        """
        t0 = time.perf_counter()
        opts = options or SearchOptions()
        if opts.method not in self.methods:
            opts.method = "custom"
        data, cached = self._ranked(search_query or "", opts)
        ranked = data["ranked"]
        page = max(1, page)
        start = (page - 1) * page_size
        items = []
        highlight = set(data["terms"])
        for pos, (pid, score) in enumerate(ranked[start:start + page_size], start=start + 1):
            doc: Document = corpus[pid]
            items.append(self.to_result_item(doc, pos, score, search_id, highlight,
                                             data["variants"].get(pid, 1)))
        elapsed = (time.perf_counter() - t0) * 1000
        return SearchResponse(
            query=search_query, text_query=data["text_query"], terms=data["terms"],
            mode=data["mode"], matched_terms=data["matched"], total=len(ranked),
            total_before_filters=data["total_before"], results=items, page=page,
            page_size=page_size, elapsed_ms=elapsed, method=opts.method,
            constraints=data["constraints"], missing_terms=data["missing"], from_cache=cached)

    def ranked_pids(self, query, options: SearchOptions = None):
        """Full ranked list of pids (used by the evaluation script and the RAG module)."""
        data, _ = self._ranked(query, options or SearchOptions(dedup=False))
        return [pid for pid, _ in data["ranked"]]

    # ------------------------------------------------------------------
    @staticmethod
    def highlight(text, terms, max_len=260):
        """Escape the text, cut it to ``max_len`` characters and wrap in <mark> every word
        whose stem is a query term (so "printed" is highlighted for the query "print")."""
        if not text:
            return ""
        text = text.strip()
        if len(text) > max_len:
            text = text[:max_len].rsplit(" ", 1)[0] + "…"
        out = []
        for part in re.split(r"([A-Za-z0-9]+)", text):
            if part and part[0].isalnum() and stem(part.lower()) in terms:
                out.append(f"<mark>{html.escape(part)}</mark>")
            else:
                out.append(html.escape(part))
        return "".join(out)

    def to_result_item(self, doc: Document, position, score, search_id, terms=(), n_variants=1):
        return ResultItem(
            pid=doc.pid, title=doc.title, description=doc.description,
            url=f"/doc_details?pid={doc.pid}&search_id={search_id}&rank={position}",
            external_url=f"/go?pid={doc.pid}&search_id={search_id}&rank={position}",
            ranking=position, score=round(float(score), 4),
            brand=doc.brand, sub_category=doc.sub_category, seller=doc.seller,
            selling_price=doc.selling_price, actual_price=doc.actual_price,
            discount=doc.discount, average_rating=doc.average_rating,
            out_of_stock=doc.out_of_stock,
            image=(doc.images[0] if doc.images else None),
            title_html=self.highlight(doc.title, set(terms), 200),
            snippet_html=self.highlight(doc.description, set(terms)),
            n_variants=n_variants,
        )

    def similar_products(self, pid, corpus, n=4):
        """"More like this": rank the catalogue with BM25 using the product's own title terms
        (OR semantics over the title, so it always finds neighbours)."""
        idx = self.index
        terms = [t for t in dict.fromkeys(idx.title_terms.get(pid, [])) if t in idx.index]
        if not terms:
            return []
        coverage = {}
        for t in terms:
            for p in idx.index[t]:
                coverage[p] = coverage.get(p, 0) + 1
        need = max(1, round(0.6 * len(terms)))
        cand = {p for p, c in coverage.items() if c >= need and p != pid}
        ranked = idx.rank("custom", terms, cand)
        out, seen = [], {idx.labels[pid]["title"]}
        for p, s in ranked:
            if idx.labels[p]["title"] in seen:
                continue
            seen.add(idx.labels[p]["title"])
            out.append(corpus[p])
            if len(out) >= n:
                break
        return out
