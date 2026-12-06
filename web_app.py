"""
IRWA Final Project - Part 4: search engine web application with RAG and web analytics.

Run:  python web_app.py   (then open http://127.0.0.1:8088)

Pages
-----
/                    search page (search box + advanced options)
/search              results page (GET: q, method, sort, filters, page)
/doc_details         full information of one product (tracked click + dwell time)
/go                  tracked redirect to the original shop page
/dashboard           web analytics dashboard
/stats               quick list of clicked documents
/rag_compare         baseline RAG vs improved RAG for the same query (used in the report)
/analytics/export    all analytics tables as JSON
/api/search          JSON version of the search (for scripts and tests)
"""
import os
import secrets
import time
import uuid
from json import JSONEncoder

import httpagentparser  # for getting the user agent as json
from dotenv import load_dotenv
from flask import (Flask, render_template, session, request, redirect, url_for, jsonify, g,
                   abort, Response)

load_dotenv()  # take environment variables from .env

from myapp.analytics.analytics_data import AnalyticsData, ClickedDoc
from myapp.generation.rag import RAGGenerator
from myapp.search.load_corpus import load_corpus
from myapp.search.objects import Document, StatsDocument
from myapp.search.preprocessing import tokenize, remove_stopwords
from myapp.search.search_engine import SearchEngine, SearchOptions, SORT_OPTIONS, terms_presence


# *** for using method to_json in objects ***
def _default(self, obj):
    return getattr(obj.__class__, "to_json", _default.default)(obj)


_default.default = JSONEncoder().default
JSONEncoder.default = _default
# end lines ***for using method to_json in objects ***


def env_flag(name, default=False):
    return str(os.getenv(name, default)).strip().strip('"').lower() in {"1", "true", "yes"}


BASE_DIR = os.path.dirname(os.path.realpath(__file__))
DATA_FILE = os.path.join(BASE_DIR, os.getenv("DATA_FILE_PATH", "data/fashion_products_dataset.json").strip('"'))
CACHE_FILE = os.path.join(BASE_DIR, "data", "index_cache.pkl")
W2V_FILE = os.path.join(BASE_DIR, "data", "word2vec.kv")
ANALYTICS_FILE = os.getenv("ANALYTICS_FILE", "").strip('"')
VISITOR_COOKIE = "irwa_visitor_id"
PAGE_SIZE = 20

# instantiate the Flask application
app = Flask(__name__)
# random 'secret_key' is used for persisting data in secure cookie
app.secret_key = (os.getenv("SECRET_KEY") or secrets.token_hex(16)).strip('"')
# open browser dev tool to see the cookies
app.config["SESSION_COOKIE_NAME"] = (os.getenv("SESSION_COOKIE_NAME") or "IRWA_SEARCH_ENGINE").strip('"')

# load documents corpus into memory (pid -> Document, used to display results)
t0 = time.time()
corpus = load_corpus(DATA_FILE)
print(f"\nCorpus is loaded: {len(corpus)} products in {time.time() - t0:.1f}s")
# instantiate our search engine (builds the inverted index or loads it from data/index_cache.pkl)
search_engine = SearchEngine(DATA_FILE, CACHE_FILE, enable_word2vec=env_flag("ENABLE_WORD2VEC"),
                             w2v_path=W2V_FILE)
# instantiate our in memory persistence
analytics_data = AnalyticsData(persist_path=os.path.join(BASE_DIR, ANALYTICS_FILE) if ANALYTICS_FILE else None,
                               enable_geoip=env_flag("ENABLE_GEOIP"))
# instantiate RAG generator
rag_generator = RAGGenerator()

SUB_CATEGORIES = sorted({d.sub_category for d in corpus.values() if d.sub_category},
                        key=lambda s: -sum(1 for d in corpus.values() if d.sub_category == s))[:15]
EXAMPLE_QUERIES = ["men slim jeans blue", "women printed kurta", "men polo shirt under 600",
                   "women sweatshirt cotton", "men track pants 4 stars"]


def is_informative(term: str) -> bool:
    """A term is informative for mission detection if it occurs in < 20% of the products
    (so 'men', 'women', 'shirt' do not link two unrelated queries)."""
    postings = search_engine.index.index.get(term)
    return bool(postings) and len(postings) / search_engine.index.N < 0.20


@app.template_filter("crawl_date")
def crawl_date(value):
    """crawled_at is stored as epoch milliseconds (or as a date string in older files)."""
    from datetime import datetime
    try:
        v = float(value)
        return datetime.fromtimestamp(v / 1000 if v > 1e11 else v).strftime("%d/%m/%Y %H:%M")
    except (TypeError, ValueError):
        return value or "-"


# ======================================================================== tracking hooks
SKIP_TRACKING = ("static", "track_dwell")


@app.before_request
def before_request():
    """Identify the visitor (persistent cookie) and the physical session (Flask session with a
    30-minute inactivity rule) before every page."""
    g.t0 = time.perf_counter()
    if request.endpoint in SKIP_TRACKING or request.endpoint is None:
        return
    visitor_id = request.cookies.get(VISITOR_COOKIE) or f"v-{uuid.uuid4().hex[:12]}"
    g.new_visitor_cookie = VISITOR_COOKIE not in request.cookies
    g.visitor_id = visitor_id
    ip = request.headers.get("X-Forwarded-For", request.remote_addr or "").split(",")[0].strip()
    ua = request.headers.get("User-Agent", "")
    analytics_data.touch_visitor(visitor_id, ua, httpagentparser.detect(ua), ip,
                                 request.headers.get("Accept-Language", ""))
    sid = analytics_data.get_session(session.get("sid"), session.get("last_seen"), visitor_id, request.path)
    session["sid"], session["last_seen"] = sid, time.time()
    g.session_id = sid
    # server-side dwell time: the user came back to the results page after clicking a result
    pending = session.get("pending_click")
    if pending and request.endpoint in ("search", "index"):
        analytics_data.save_dwell(pending["click_id"], time.time() - pending["ts"], source="server")
        session.pop("pending_click", None)


@app.after_request
def after_request(response):
    if request.endpoint in SKIP_TRACKING or request.endpoint is None or not hasattr(g, "session_id"):
        return response
    latency = (time.perf_counter() - g.t0) * 1000
    analytics_data.save_request(g.session_id, g.visitor_id, request.method, request.path, request.endpoint,
                                response.status_code, latency, request.referrer or "",
                                request.query_string.decode(errors="ignore"))
    if getattr(g, "new_visitor_cookie", False):
        response.set_cookie(VISITOR_COOKIE, g.visitor_id, max_age=365 * 24 * 3600, samesite="Lax")
    return response


# ======================================================================== helpers
def options_from_request(args) -> SearchOptions:
    def num(name):
        v = (args.get(name) or "").strip()
        try:
            return float(v) if v else None
        except ValueError:
            return None

    return SearchOptions(
        method=args.get("method", "custom"),
        sort=args.get("sort", "relevance") if args.get("sort") in SORT_OPTIONS else "relevance",
        in_stock=args.get("in_stock") in ("1", "on", "true"),
        min_price=num("min_price"), max_price=num("max_price"), min_rating=num("min_rating"),
        sub_category=args.get("sub_category") or None,
        dedup=args.get("dedup", "1") in ("1", "on", "true"),
    )


def search_meta(resp, opts):
    """Search information given to the RAG generator. In partial mode it also says which query
    words each product contains, so the LLM does not have to guess what is missing."""
    meta = {"mode": resp.mode, "terms": resp.terms, "matched_terms": resp.matched_terms,
            "missing_terms": resp.missing_terms, "total": resp.total, "filters": opts.active_filters()}
    if resp.mode == "partial":
        meta.update(terms_presence(search_engine.index, resp))
    return meta


# ======================================================================== pages
@app.route('/')
def index():
    return render_template('index.html', page_title="Welcome", methods=search_engine.methods,
                           sort_options=SORT_OPTIONS, sub_categories=SUB_CATEGORIES,
                           examples=EXAMPLE_QUERIES, opts=SearchOptions(), n_docs=len(corpus))


@app.route('/search', methods=['GET', 'POST'])
def search():
    """Search action: the query of the form is passed to the search engine. GET is used so
    that the results page can be bookmarked and the browser 'back' button works."""
    if request.method == 'POST':  # compatibility with the template form
        return redirect(url_for('search', q=request.form.get('search-query', '')))
    query = (request.args.get('q') or request.args.get('search-query') or '').strip()
    if not query:
        return redirect(url_for('index'))
    opts = options_from_request(request.args)
    try:
        page = max(1, int(request.args.get('page', 1)))
    except ValueError:
        page = 1

    # a new search id per new query (pagination keeps the id of the query)
    search_id = request.args.get('sid', type=int)
    new_query = search_id is None or search_id not in analytics_data.fact_queries
    if new_query:
        search_id = analytics_data.reserve_search_id()

    resp = search_engine.search(query, search_id, corpus, opts, page=page, page_size=PAGE_SIZE)

    if new_query:
        words = remove_stopwords(tokenize(resp.text_query))
        analytics_data.save_query(
            search_id, g.session_id, g.visitor_id, query, resp.terms, words,
            [t for t in resp.terms if is_informative(t)], opts.method, opts.sort, opts.active_filters(),
            resp.total, resp.mode, resp.elapsed_ms, [r.pid for r in resp.results])

    session['last_search_query'] = query
    session['last_search_url'] = request.full_path
    session['last_found_count'] = resp.total
    return render_template('results.html', page_title=f"{query} - Results", resp=resp, opts=opts,
                           search_id=search_id, methods=search_engine.methods, sort_options=SORT_OPTIONS,
                           sub_categories=SUB_CATEGORIES, args=request.args)


@app.route('/rag')
def rag():
    """Improved RAG summary of a search (loaded asynchronously by the results page)."""
    search_id = request.args.get('search_id', type=int)
    q = analytics_data.fact_queries.get(search_id)
    if q is None:
        return jsonify({"html": "", "outcome": "error"}), 404
    opts = SearchOptions(method=q.method, sort="relevance", **{k: v for k, v in q.filters.items()})
    resp = search_engine.search(q.query, search_id, corpus, opts, page=1, page_size=30)
    docs = [corpus[r.pid] for r in resp.results]
    ans = rag_generator.generate_improved(q.query, docs, search_meta(resp, opts))
    analytics_data.save_rag(search_id, g.session_id, "improved", ans.outcome, ans.latency_ms)
    return jsonify({"html": RAGGenerator.to_html(ans.text, search_id), "outcome": ans.outcome,
                    "latency_ms": round(ans.latency_ms)})


@app.route('/rag_compare')
def rag_compare():
    """Baseline vs improved RAG on exactly the same retrieved products (for the report)."""
    query = (request.args.get('q') or '').strip()
    data = None
    if query:
        opts = options_from_request(request.args)
        opts_nodedup = SearchOptions(**{**opts.__dict__, "dedup": False})
        resp = search_engine.search(query, 0, corpus, opts_nodedup, page=1, page_size=30)
        docs = [corpus[r.pid] for r in resp.results]
        t0 = time.perf_counter()
        baseline = rag_generator.generate_response(query, resp.results[:20])
        base_ms = (time.perf_counter() - t0) * 1000
        improved = rag_generator.generate_improved(query, docs, search_meta(resp, opts_nodedup))
        base_context = "\n".join(f"- PID: {r.pid}, Title: {r.title}" for r in resp.results[:20])
        data = dict(resp=resp, baseline_html=RAGGenerator.to_html(baseline), base_ms=base_ms,
                    improved=improved, improved_html=RAGGenerator.to_html(improved.text),
                    base_context=base_context)
    return render_template('rag_compare.html', page_title="RAG comparison", query=query, data=data,
                           examples=["men slim jeans blue", "women printed kurta under 500",
                                     "red velvet tuxedo", "men polo shirt", "asdfgh"])


@app.route('/doc_details', methods=['GET'])
def doc_details():
    """Document details page: all the information of the product. The visit is stored as a
    click (with the query and the rank it came from) and the page sends the dwell time."""
    pid = request.args.get("pid", "")
    doc: Document = corpus.get(pid)
    if doc is None:
        abort(404)
    search_id = request.args.get("search_id", type=int)
    rank = request.args.get("rank", type=int)
    src = request.args.get("src", "details")
    click_id = analytics_data.save_click(g.session_id, g.visitor_id, pid, search_id, rank,
                                         click_type=src if src in ("rag", "similar") else "details")
    session["pending_click"] = {"click_id": click_id, "ts": time.time()}
    q = analytics_data.fact_queries.get(search_id) if search_id else None
    similar = search_engine.similar_products(pid, corpus)
    return render_template('doc_details.html', page_title=doc.title, doc=doc, click_id=click_id,
                           query=q.query if q else None, rank=rank,
                           back_url=session.get('last_search_url'), similar=similar, search_id=search_id)


@app.route('/go')
def go():
    """Tracked redirect to the original product page (external click)."""
    pid = request.args.get("pid", "")
    doc = corpus.get(pid)
    if doc is None or not doc.url:
        abort(404)
    analytics_data.save_click(g.session_id, g.visitor_id, pid, request.args.get("search_id", type=int),
                              request.args.get("rank", type=int), click_type="external")
    return redirect(doc.url)


@app.route('/track/dwell', methods=['POST'])
def track_dwell():
    """Receives the dwell time sent with navigator.sendBeacon from the details page."""
    data = request.get_json(silent=True) or request.form
    try:
        ok = analytics_data.save_dwell(data.get("click_id"), float(data.get("ms", -1)) / 1000.0, "beacon")
    except (TypeError, ValueError):
        ok = False
    if ok and session.get("pending_click", {}).get("click_id") == data.get("click_id"):
        session.pop("pending_click", None)
    return ("", 204) if ok else ("", 400)


@app.route('/stats', methods=['GET'])
def stats():
    """Quick list of clicked documents, most clicked first."""
    docs = []
    for doc_id, count in analytics_data.fact_clicks_count.items():
        row: Document = corpus[doc_id]
        docs.append(StatsDocument(pid=row.pid, title=row.title, description=row.description,
                                  url=row.url, count=count))
    docs.sort(key=lambda doc: doc.count, reverse=True)
    return render_template('stats.html', clicks_data=docs, page_title="Stats")


@app.route('/dashboard', methods=['GET'])
def dashboard():
    data = analytics_data.dashboard_data(corpus)
    return render_template('dashboard.html', page_title="Dashboard", d=data)


@app.route('/analytics/export')
def analytics_export():
    import json
    return Response(json.dumps(analytics_data.to_dict(), indent=1), mimetype="application/json",
                    headers={"Content-Disposition": "attachment; filename=analytics_export.json"})


@app.route('/api/search')
def api_search():
    """JSON search: /api/search?q=men+slim+jeans&method=bm25&page=1"""
    opts = options_from_request(request.args)
    resp = search_engine.search(request.args.get('q', ''), 0, corpus, opts,
                                page=request.args.get('page', 1, type=int), page_size=PAGE_SIZE)
    return jsonify({"query": resp.query, "terms": resp.terms, "mode": resp.mode, "total": resp.total,
                    "elapsed_ms": round(resp.elapsed_ms, 2), "method": resp.method,
                    "results": [{"rank": r.ranking, "pid": r.pid, "score": r.score, "title": r.title,
                                 "price": r.selling_price, "rating": r.average_rating} for r in resp.results]})


# Altair example of the template, kept as an extra chart of the dashboard
@app.route('/plot_number_of_views', methods=['GET'])
def plot_number_of_views():
    return analytics_data.plot_number_of_views()


@app.errorhandler(404)
def not_found(e):
    return render_template('error.html', page_title="Not found", message="Page or product not found."), 404


if __name__ == "__main__":
    # use_reloader=False: the debug reloader re-scans every module file each second and slows requests down
    app.run(port=8088, host="0.0.0.0", threaded=False, debug=env_flag("DEBUG"), use_reloader=False)
