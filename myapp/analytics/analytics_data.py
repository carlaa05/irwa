"""
Web analytics: data collection and storage (Part 4 - Web Analytics).

Data model (star schema)
------------------------
Fact tables (one row per event):
    fact_requests  every HTTP request (path, status, latency, referrer)       -> FactRequest
    fact_queries   every search submitted (text, terms, method, filters ...)  -> FactQuery
    fact_clicks    every click on a result (rank, dwell time, type)           -> FactClick
    fact_rag       every LLM summary generated (mode, latency, outcome)       -> FactRag
Dimension tables (described by the facts through their keys):
    dim_visitors   browser, OS, device, IP, country/city, language            -> DimVisitor
    dim_sessions   physical sessions (30 min inactivity rule)                -> DimSession
    dim_missions   logical sessions = queries with the same goal             -> DimMission
    documents      the corpus itself (pid -> Document), not copied here
Time is denormalised into every fact (date, hour, weekday, part of the day), which is the
usual "date dimension" of a star schema but avoids a join in an in-memory store.

Storage
-------
In memory (lists and dicts), as allowed by the assignment. Optionally the whole store is
written to a JSON file after every change and reloaded at start-up, so the statistics
survive a restart: set ``ANALYTICS_FILE=data/analytics_store.json`` in ``.env``. The JSON
can be downloaded at ``/analytics/export``.
"""
import ipaddress
import json
import os
import statistics
import threading
import time
import urllib.request
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Optional

SESSION_TIMEOUT_S = 30 * 60  # physical session: a new one starts after 30 min of inactivity


def _now():
    return time.time()


def time_columns(ts: float) -> dict:
    """Denormalised date dimension for a timestamp."""
    dt = datetime.fromtimestamp(ts)
    h = dt.hour
    part = "night" if h < 6 else "morning" if h < 12 else "afternoon" if h < 20 else "evening"
    return {"date": dt.strftime("%Y-%m-%d"), "hour": h, "weekday": dt.strftime("%A"), "part_of_day": part}


def _new_id(prefix):
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


# ------------------------------------------------------------------ dimension tables
@dataclass
class DimVisitor:
    visitor_id: str
    first_seen: float
    last_seen: float
    user_agent: str = ""
    browser: str = "Unknown"
    browser_version: str = ""
    os: str = "Unknown"
    device: str = "Desktop"          # Desktop | Mobile | Tablet | Bot
    ip: str = ""
    country: Optional[str] = None
    city: Optional[str] = None
    language: Optional[str] = None
    n_sessions: int = 0


@dataclass
class DimSession:
    session_id: str
    visitor_id: str
    start: float
    last_activity: float
    landing_page: str = "/"
    n_requests: int = 0
    n_queries: int = 0
    n_clicks: int = 0
    missions: List[str] = field(default_factory=list)

    @property
    def duration_s(self):
        return self.last_activity - self.start


@dataclass
class DimMission:
    mission_id: str
    session_id: str
    visitor_id: str
    start: float
    queries: List[str] = field(default_factory=list)   # raw query texts, in order
    search_ids: List[int] = field(default_factory=list)
    terms: List[str] = field(default_factory=list)     # informative terms of the mission


# ------------------------------------------------------------------ fact tables
@dataclass
class FactRequest:
    request_id: int
    ts: float
    session_id: str
    visitor_id: str
    method: str
    path: str
    endpoint: str
    status: int
    latency_ms: float
    referrer: str = ""
    args: str = ""
    date: str = ""
    hour: int = 0
    weekday: str = ""
    part_of_day: str = ""


@dataclass
class FactQuery:
    search_id: int
    ts: float
    session_id: str
    visitor_id: str
    mission_id: str
    query: str
    terms: List[str]               # stemmed terms used by the engine
    words: List[str]               # readable words (lowercase, no stop words) for reports
    n_terms: int
    n_chars: int
    order_in_session: int          # 1 = first query of the physical session
    method: str
    sort: str
    filters: dict
    n_results: int
    mode: str                      # and | partial | empty
    latency_ms: float
    is_reformulation: bool         # same mission as the previous query
    shown_pids: List[str] = field(default_factory=list)
    date: str = ""
    hour: int = 0
    weekday: str = ""
    part_of_day: str = ""


@dataclass
class FactClick:
    click_id: str
    ts: float
    search_id: Optional[int]
    session_id: str
    visitor_id: str
    pid: str
    rank: Optional[int]
    click_type: str                # details | external | similar
    query: str = ""
    method: str = ""
    dwell_s: Optional[float] = None
    dwell_source: Optional[str] = None   # beacon | server
    date: str = ""
    hour: int = 0
    weekday: str = ""
    part_of_day: str = ""


@dataclass
class FactRag:
    search_id: int
    ts: float
    session_id: str
    mode: str                      # improved | baseline
    outcome: str                   # llm | no_results | fallback | error
    latency_ms: float


class AnalyticsData:
    """In-memory analytics store with a star schema (see module docstring)."""

    def __init__(self, persist_path: Optional[str] = None, enable_geoip: bool = False):
        self.lock = threading.RLock()
        self.dim_visitors: Dict[str, DimVisitor] = {}
        self.dim_sessions: Dict[str, DimSession] = {}
        self.dim_missions: Dict[str, DimMission] = {}
        self.fact_requests: List[FactRequest] = []
        self.fact_queries: Dict[int, FactQuery] = {}
        self.fact_clicks: Dict[str, FactClick] = {}
        self.fact_rag: List[FactRag] = []
        # kept for backwards compatibility with the template: pid -> number of clicks
        self.fact_clicks_count: Dict[str, int] = defaultdict(int)
        self.persist_path = persist_path
        self.enable_geoip = enable_geoip
        self._geo_cache = {}
        self._next_search_id = 1
        self._next_request_id = 1
        if persist_path and os.path.exists(persist_path):
            self.load(persist_path)

    # ============================================================ visitors & sessions
    @staticmethod
    def parse_user_agent(user_agent: str, agent: dict):
        """Browser, version, OS and device type from the httpagentparser output."""
        ua = (user_agent or "").lower()
        browser = (agent.get("browser") or {}).get("name") or "Unknown"
        version = (agent.get("browser") or {}).get("version") or ""
        os_name = (agent.get("os") or {}).get("name") or (agent.get("platform") or {}).get("name") or "Unknown"
        if agent.get("bot") or any(b in ua for b in ("bot", "crawler", "spider", "curl", "python-requests")):
            device = "Bot"
        elif "ipad" in ua or "tablet" in ua:
            device = "Tablet"
        elif "mobi" in ua or "android" in ua or "iphone" in ua:
            device = "Mobile"
        else:
            device = "Desktop"
        return browser, str(version), os_name, device

    def geolocate(self, ip: str):
        """(country, city) of an IP with the free ip-api.com service (optional bonus).
        Private / local addresses are reported as 'Local network'. Cached per IP."""
        if not ip:
            return None, None
        if ip in self._geo_cache:
            return self._geo_cache[ip]
        result = (None, None)
        try:
            if ipaddress.ip_address(ip).is_private or ipaddress.ip_address(ip).is_loopback:
                result = ("Local network", "Local network")
            elif self.enable_geoip:
                with urllib.request.urlopen(f"http://ip-api.com/json/{ip}?fields=status,country,city",
                                            timeout=1.5) as r:
                    data = json.loads(r.read().decode())
                if data.get("status") == "success":
                    result = (data.get("country"), data.get("city"))
        except Exception as e:
            print("[analytics] geolocation failed:", e)
        self._geo_cache[ip] = result
        return result

    def touch_visitor(self, visitor_id, user_agent, agent, ip, language):
        with self.lock:
            now = _now()
            v = self.dim_visitors.get(visitor_id)
            if v is None:
                browser, version, os_name, device = self.parse_user_agent(user_agent, agent)
                country, city = self.geolocate(ip)
                v = DimVisitor(visitor_id, now, now, user_agent or "", browser, version, os_name, device,
                               ip or "", country, city, (language or "")[:20] or None)
                self.dim_visitors[visitor_id] = v
            v.last_seen = now
            return v

    def get_session(self, session_id: Optional[str], last_seen: Optional[float], visitor_id: str,
                    path: str):
        """Return the current physical session id, opening a new one if there is none or if
        the user has been inactive for more than SESSION_TIMEOUT_S."""
        with self.lock:
            now = _now()
            if (not session_id or session_id not in self.dim_sessions
                    or last_seen is None or now - last_seen > SESSION_TIMEOUT_S):
                session_id = _new_id("s")
                self.dim_sessions[session_id] = DimSession(session_id, visitor_id, now, now, path)
                if visitor_id in self.dim_visitors:
                    self.dim_visitors[visitor_id].n_sessions += 1
            s = self.dim_sessions[session_id]
            s.last_activity = now
            return session_id

    # ============================================================ requests
    def save_request(self, session_id, visitor_id, method, path, endpoint, status, latency_ms,
                     referrer="", args=""):
        with self.lock:
            ts = _now()
            self.fact_requests.append(FactRequest(self._next_request_id, ts, session_id, visitor_id, method,
                                                  path, endpoint or "", status, round(latency_ms, 2),
                                                  (referrer or "")[:300], (args or "")[:300], **time_columns(ts)))
            self._next_request_id += 1
            if session_id in self.dim_sessions:
                self.dim_sessions[session_id].n_requests += 1
        self._persist()

    # ============================================================ queries & missions
    def save_query_terms(self, terms: str) -> int:
        """Kept from the template (returns a new search id); use save_query in the app."""
        with self.lock:
            sid = self._next_search_id
            self._next_search_id += 1
            return sid

    def _assign_mission(self, session_id, visitor_id, informative_terms, query, search_id, ts):
        """Logical session (mission): the query continues the current mission of the physical
        session if it shares at least one *informative* term with it (very frequent terms such
        as 'men' or 'women' are not informative, see is_informative in web_app.py);
        otherwise a new mission starts."""
        s = self.dim_sessions[session_id]
        current = self.dim_missions.get(s.missions[-1]) if s.missions else None
        if current is not None and set(current.terms) & set(informative_terms):
            m, continued = current, True
        else:
            m = DimMission(_new_id("m"), session_id, visitor_id, ts)
            self.dim_missions[m.mission_id] = m
            s.missions.append(m.mission_id)
            continued = False
        m.queries.append(query)
        m.search_ids.append(search_id)
        m.terms = list(dict.fromkeys(m.terms + list(informative_terms)))
        return m.mission_id, continued

    def reserve_search_id(self) -> int:
        """New search id, reserved before searching so that result links can carry it."""
        with self.lock:
            sid = self._next_search_id
            self._next_search_id += 1
            return sid

    def save_query(self, search_id, session_id, visitor_id, query, terms, words, informative_terms, method,
                   sort, filters, n_results, mode, latency_ms, shown_pids) -> int:
        with self.lock:
            ts = _now()
            s = self.dim_sessions[session_id]
            s.n_queries += 1
            mission_id, continued = self._assign_mission(session_id, visitor_id, informative_terms,
                                                         query, search_id, ts)
            self.fact_queries[search_id] = FactQuery(
                search_id, ts, session_id, visitor_id, mission_id, query, list(terms), list(words),
                len(terms), len(query), s.n_queries, method, sort, dict(filters), n_results, mode,
                round(latency_ms, 2), continued and s.n_queries > 1, list(shown_pids), **time_columns(ts))
        self._persist()
        return search_id

    # ============================================================ clicks & dwell time
    def save_click(self, session_id, visitor_id, pid, search_id=None, rank=None, click_type="details") -> str:
        with self.lock:
            ts = _now()
            q = self.fact_queries.get(search_id) if search_id is not None else None
            click = FactClick(_new_id("c"), ts, search_id, session_id, visitor_id, pid, rank, click_type,
                              q.query if q else "", q.method if q else "", **time_columns(ts))
            self.fact_clicks[click.click_id] = click
            self.fact_clicks_count[pid] += 1
            if session_id in self.dim_sessions:
                self.dim_sessions[session_id].n_clicks += 1
        self._persist()
        return click.click_id

    def save_dwell(self, click_id, seconds, source="beacon"):
        """Dwell time = time between the click on a result and the return to the results page.
        'beacon': measured in the browser on the details page (pagehide / visibilitychange);
        'server': difference between the click and the next request of the same session.
        A beacon value always replaces a server estimate."""
        with self.lock:
            c = self.fact_clicks.get(click_id)
            if c is None or seconds is None or seconds < 0:
                return False
            if c.dwell_s is None or source == "beacon":
                c.dwell_s = round(min(float(seconds), 3600.0), 2)
                c.dwell_source = source
        self._persist()
        return True

    def save_rag(self, search_id, session_id, mode, outcome, latency_ms):
        with self.lock:
            self.fact_rag.append(FactRag(search_id, _now(), session_id, mode, outcome, round(latency_ms, 1)))
        self._persist()

    # ============================================================ dashboard
    def dashboard_data(self, corpus) -> dict:
        """All the indicators and series shown in /dashboard."""
        with self.lock:
            queries = list(self.fact_queries.values())
            clicks = list(self.fact_clicks.values())
            sessions = list(self.dim_sessions.values())
            visitors = list(self.dim_visitors.values())
            requests_ = list(self.fact_requests)
            rag = list(self.fact_rag)
            missions = list(self.dim_missions.values())

        def mean(xs):
            xs = [x for x in xs if x is not None]
            return round(statistics.mean(xs), 2) if xs else 0

        def median(xs):
            xs = [x for x in xs if x is not None]
            return round(statistics.median(xs), 2) if xs else 0

        result_clicks = [c for c in clicks if c.search_id is not None and c.rank]
        clicks_by_search = defaultdict(list)
        for c in result_clicks:
            clicks_by_search[c.search_id].append(c)
        clicked_queries = [q for q in queries if q.search_id in clicks_by_search]
        first_rank = {sid: min(c.rank for c in cs) for sid, cs in clicks_by_search.items()}
        dwell = [c.dwell_s for c in clicks if c.dwell_s is not None]
        session_with_query = [s for s in sessions if s.n_queries > 0]

        kpis = {
            "visitors": len(visitors),
            "sessions": len(sessions),
            "requests": len(requests_),
            "queries": len(queries),
            "clicks": len(clicks),
            "ctr": round(100 * len(clicked_queries) / len(queries), 1) if queries else 0,
            "clicks_per_query": round(len(result_clicks) / len(queries), 2) if queries else 0,
            "mrr": round(sum(1 / first_rank[q.search_id] for q in clicked_queries) / len(queries), 3) if queries else 0,
            "avg_click_rank": mean([c.rank for c in result_clicks]),
            "avg_dwell": mean(dwell),
            "median_dwell": median(dwell),
            "zero_result_rate": round(100 * sum(q.mode == "empty" for q in queries) / len(queries), 1) if queries else 0,
            "partial_rate": round(100 * sum(q.mode == "partial" for q in queries) / len(queries), 1) if queries else 0,
            "avg_terms": mean([q.n_terms for q in queries]),
            "avg_session_min": round(mean([s.duration_s for s in sessions]) / 60, 1) if sessions else 0,
            "queries_per_session": round(len(queries) / len(session_with_query), 2) if session_with_query else 0,
            "missions": len(missions),
            "queries_per_mission": round(len(queries) / len(missions), 2) if missions else 0,
            "reformulation_rate": round(100 * sum(q.is_reformulation for q in queries) / len(queries), 1) if queries else 0,
            "avg_search_ms": mean([q.latency_ms for q in queries]),
            "avg_rag_ms": mean([r.latency_ms for r in rag if r.outcome == "llm"]),
            "returning_visitors": sum(v.n_sessions > 1 for v in visitors),
        }

        hours = list(range(24))
        q_hour = Counter(q.hour for q in queries)
        c_hour = Counter(c.hour for c in clicks)
        days = sorted({q.date for q in queries} | {c.date for c in clicks} | {r.date for r in requests_})
        q_day, r_day = Counter(q.date for q in queries), Counter(r.date for r in requests_)
        weekdays = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        q_wd = Counter(q.weekday for q in queries)

        top_queries = Counter(q.query.strip().lower() for q in queries).most_common(10)
        top_words = Counter(w for q in queries for w in q.words).most_common(15)
        qlen = Counter(min(q.n_terms, 6) for q in queries)

        rank_dist = Counter(min(c.rank, 21) for c in result_clicks)
        rank_labels = [str(i) for i in range(1, 21)] + [">20"]

        buckets = [(0, 5, "<5 s"), (5, 15, "5-15 s"), (15, 30, "15-30 s"), (30, 60, "30-60 s"),
                   (60, 120, "1-2 min"), (120, 10 ** 9, ">2 min")]
        dwell_hist = [sum(lo <= d < hi for d in dwell) for lo, hi, _ in buckets]

        def counts(attr, items):
            return Counter(getattr(i, attr) or "Unknown" for i in items).most_common(8)

        # online comparison of the ranking methods (A/B style): CTR and MRR per method
        per_method = defaultdict(lambda: {"queries": 0, "clicked": 0, "rr": 0.0})
        for q in queries:
            pm = per_method[q.method]
            pm["queries"] += 1
            if q.search_id in first_rank:
                pm["clicked"] += 1
                pm["rr"] += 1 / first_rank[q.search_id]
        methods = sorted(per_method)
        method_rows = [{"method": m, "queries": per_method[m]["queries"],
                        "ctr": round(100 * per_method[m]["clicked"] / per_method[m]["queries"], 1),
                        "mrr": round(per_method[m]["rr"] / per_method[m]["queries"], 3)} for m in methods]

        filter_usage = Counter(k for q in queries for k in q.filters)
        sort_usage = Counter(q.sort for q in queries)

        # top clicked documents
        by_doc = defaultdict(list)
        for c in clicks:
            by_doc[c.pid].append(c)
        top_docs = []
        for pid, cs in sorted(by_doc.items(), key=lambda kv: -len(kv[1]))[:10]:
            doc = corpus.get(pid)
            top_docs.append({"pid": pid, "title": doc.title if doc else pid, "clicks": len(cs),
                             "avg_rank": mean([c.rank for c in cs if c.rank]),
                             "avg_dwell": mean([c.dwell_s for c in cs]),
                             "queries": ", ".join(sorted({c.query for c in cs if c.query}))[:120]})

        zero = Counter(q.query.strip().lower() for q in queries if q.mode in ("empty", "partial")).most_common(10)

        endpoints = defaultdict(list)
        for r in requests_:
            endpoints[r.endpoint or r.path].append(r.latency_ms)
        endpoint_rows = sorted([{"endpoint": e, "requests": len(v), "avg_ms": mean(v)}
                                for e, v in endpoints.items()], key=lambda r: -r["requests"])[:12]
        status = Counter(str(r.status) for r in requests_).most_common()

        sessions_rows = []
        for s in sorted(sessions, key=lambda s: -s.start)[:15]:
            v = self.dim_visitors.get(s.visitor_id)
            sessions_rows.append({
                "session_id": s.session_id, "visitor": s.visitor_id[-6:],
                "start": datetime.fromtimestamp(s.start).strftime("%d/%m %H:%M"),
                "duration_min": round(s.duration_s / 60, 1), "requests": s.n_requests,
                "queries": s.n_queries, "clicks": s.n_clicks, "missions": len(s.missions),
                "device": f"{v.browser} / {v.os} / {v.device}" if v else "",
            })
        mission_rows = []
        for m in sorted(missions, key=lambda m: -m.start)[:15]:
            mission_rows.append({"mission_id": m.mission_id, "session": m.session_id[-6:],
                                 "start": datetime.fromtimestamp(m.start).strftime("%d/%m %H:%M"),
                                 "n": len(m.queries), "queries": " → ".join(m.queries)[:200]})

        # research missions: the same informative terms searched by one visitor in >1 session
        research = []
        by_visitor = defaultdict(list)
        for m in missions:
            by_visitor[m.visitor_id].append(m)
        for vid, ms in by_visitor.items():
            term_sessions = defaultdict(set)
            for m in ms:
                for t in m.terms:
                    term_sessions[t].add(m.session_id)
            for t, ss in term_sessions.items():
                if len(ss) > 1:
                    research.append({"visitor": vid[-6:], "term": t, "sessions": len(ss)})

        return {
            "kpis": kpis,
            "hours": hours, "q_hour": [q_hour[h] for h in hours], "c_hour": [c_hour[h] for h in hours],
            "days": days, "q_day": [q_day[d] for d in days], "r_day": [r_day[d] for d in days],
            "weekdays": weekdays, "q_weekday": [q_wd[d] for d in weekdays],
            "top_queries": top_queries, "top_words": top_words,
            "qlen_labels": ["1", "2", "3", "4", "5", "6+"], "qlen": [qlen[i] for i in range(1, 7)],
            "rank_labels": rank_labels, "rank_dist": [rank_dist[i] for i in range(1, 22)],
            "dwell_labels": [b[2] for b in buckets], "dwell_hist": dwell_hist,
            "browsers": counts("browser", visitors), "os": counts("os", visitors),
            "devices": counts("device", visitors),
            "countries": Counter(f"{v.country or 'Unknown'} / {v.city or '-'}" for v in visitors).most_common(8),
            "parts_of_day": Counter(q.part_of_day for q in queries).most_common(),
            "method_rows": method_rows,
            "filter_usage": filter_usage.most_common(), "sort_usage": sort_usage.most_common(),
            "modes": Counter(q.mode for q in queries).most_common(),
            "top_docs": top_docs, "zero_queries": zero,
            "endpoint_rows": endpoint_rows, "status": status,
            "sessions_rows": sessions_rows, "mission_rows": mission_rows, "research": research[:15],
            "rag": Counter(f"{r.mode}:{r.outcome}" for r in rag).most_common(),
        }

    # ============================================================ export / persistence
    def to_dict(self):
        with self.lock:
            return {
                "dim_visitors": [asdict(v) for v in self.dim_visitors.values()],
                "dim_sessions": [asdict(s) for s in self.dim_sessions.values()],
                "dim_missions": [asdict(m) for m in self.dim_missions.values()],
                "fact_requests": [asdict(r) for r in self.fact_requests],
                "fact_queries": [asdict(q) for q in self.fact_queries.values()],
                "fact_clicks": [asdict(c) for c in self.fact_clicks.values()],
                "fact_rag": [asdict(r) for r in self.fact_rag],
            }

    def _persist(self):
        if not self.persist_path:
            return
        try:
            tmp = self.persist_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f)
            os.replace(tmp, self.persist_path)
        except Exception as e:
            print("[analytics] could not save:", e)

    def load(self, path):
        try:
            with open(path, encoding="utf-8") as f:
                d = json.load(f)
            self.dim_visitors = {r["visitor_id"]: DimVisitor(**r) for r in d.get("dim_visitors", [])}
            self.dim_sessions = {r["session_id"]: DimSession(**r) for r in d.get("dim_sessions", [])}
            self.dim_missions = {r["mission_id"]: DimMission(**r) for r in d.get("dim_missions", [])}
            self.fact_requests = [FactRequest(**r) for r in d.get("fact_requests", [])]
            self.fact_queries = {r["search_id"]: FactQuery(**r) for r in d.get("fact_queries", [])}
            self.fact_clicks = {r["click_id"]: FactClick(**r) for r in d.get("fact_clicks", [])}
            self.fact_rag = [FactRag(**r) for r in d.get("fact_rag", [])]
            for c in self.fact_clicks.values():
                self.fact_clicks_count[c.pid] += 1
            self._next_search_id = max(self.fact_queries, default=0) + 1
            self._next_request_id = max((r.request_id for r in self.fact_requests), default=0) + 1
            print(f"[analytics] loaded {len(self.fact_queries)} queries, {len(self.fact_clicks)} clicks from {path}")
        except Exception as e:
            print("[analytics] could not load", path, e)

    # ============================================================ Altair example (template)
    def plot_number_of_views(self):
        """Altair bar chart of clicks per document (kept from the template)."""
        import altair as alt
        import pandas as pd
        data = [{'Document ID': doc_id, 'Number of Views': count} for doc_id, count in self.fact_clicks_count.items()]
        df = pd.DataFrame(data if data else [{'Document ID': '-', 'Number of Views': 0}])
        chart = alt.Chart(df).mark_bar().encode(x='Document ID', y='Number of Views').properties(
            title='Number of Views per Document')
        return chart.to_html()


class ClickedDoc:
    def __init__(self, doc_id, description, counter):
        self.doc_id = doc_id
        self.description = description
        self.counter = counter

    def to_json(self):
        return self.__dict__

    def __str__(self):
        return json.dumps(self.__dict__)
