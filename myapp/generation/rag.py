"""
Retrieval-Augmented Generation (Part 4 - RAG).

Two generators share the same retrieved products:

* ``generate_response``  - the BASELINE given with the template (prompt and context unchanged),
  kept so that both versions can be compared on the same results (page /rag_compare).
* ``generate_improved``  - our version, with three improvements:

  I1. Rich, de-duplicated context. The baseline sends only "PID + title" of the 20 first
      results. Many of them are near-duplicates (the same product in another colour) and the
      title has no price, rating, stock or material, so the LLM cannot justify a choice. We
      send the 8 best *distinct* products with brand, price, MRP, discount, rating, stock,
      key attributes from product_details and a short description.
  I2. Refined, grounded prompt. A system message with explicit rules: use only the listed
      products, cite every product with its PID, never invent attributes, check the user's
      constraints (gender, colour, price...), prefer in-stock products, fixed short format,
      same language as the user, low temperature.
  I3. Handling of "no good products". (a) No results -> no LLM call at all: a deterministic
      message with concrete suggestions. (b) Partial matches (no product contains all the
      words) -> the context says so and the model must start by saying there is no exact
      match. (c) The answer is validated: PIDs that are not in the context are flagged as
      hallucinations and the deterministic summary is shown instead. (d) If the API is not
      available a deterministic summary (best match, cheapest, best rated) is shown.

Answers are cached per (mode, query, retrieved pids) to save API calls and time.
"""
import html
import os
import re
import time
from dataclasses import dataclass, field
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()  # take environment variables from .env

NO_FIT = "There are no good products that fit the request based on the retrieved results."
DEFAULT_ANSWER = "RAG is not available. Check your credentials (.env file) or account limits."
KEY_DETAILS = ["Fabric", "Color", "Pattern", "Fit", "Sleeve", "Ideal For", "Neck", "Type",
               "Occasion", "Closure", "Pack of", "Rise", "Fabric Care"]
PID_RE = re.compile(r"\b[A-Z0-9]{16}\b")


@dataclass
class RagAnswer:
    text: str
    mode: str                         # improved | baseline
    outcome: str                      # llm | no_results | fallback | error | invalid_pids
    latency_ms: float = 0.0
    context: str = ""
    cited_pids: List[str] = field(default_factory=list)
    invalid_pids: List[str] = field(default_factory=list)
    html: str = ""
    rejected_text: str = ""           # LLM answer discarded by the validation (shown in /rag_compare)


class RAGGenerator:

    # ------------------------------------------------------------------ baseline (template)
    PROMPT_TEMPLATE = """
        You are an expert product advisor helping users choose the best option from retrieved e-commerce products.

        ## Instructions:
        1. Identify the single best product that matches the user's request.
        2. Present the recommendation clearly in this format:
        - Best Product: [Product PID] [Product Name]
        - Why: [Explain in plain language why this product is the best fit, referring to specific attributes like price, features, quality, or fit to user’s needs.]
        3. If there is another product that could also work, mention it briefly as an alternative.
        4. If no product is a good fit, return ONLY this exact phrase:
        "There are no good products that fit the request based on the retrieved results."

        ## Retrieved Products:
        {retrieved_results}

        ## User Request:
        {user_query}

        ## Output Format:
        - Best Product: ...
        - Why: ...
        - Alternative (optional): ...
    """

    # ------------------------------------------------------------------ improved prompt (I2)
    SYSTEM_PROMPT = """You are a shopping assistant for a fashion e-commerce site. You summarise the \
search results for the user and recommend products ONLY from the list you are given.

Rules:
1. Use only the products in the list. Never invent products, prices, materials, colours or ratings.
2. Every time you mention a product, write its PID in square brackets, e.g. [TSHFWCPHK7J5H2UU].
3. Check the user's explicit requirements (product type, gender, colour, material, fit, price limit). \
A product that violates one of them cannot be the best match. If an attribute is not in the data, say it is not stated.
4. Prefer products that are in stock; mention it if the best match is out of stock.
5. If the list says that no product contains all the words of the request, start with \
"No exact match:" and explain which part of the request is missing.
6. If none of the products fits the request, answer ONLY with this sentence: \
"There are no good products that fit the request based on the retrieved results."
7. Be concise (maximum 120 words) and answer in the same language as the user's request.

Output format (plain text, keep the labels):
Summary: <one sentence on what the results contain, e.g. how many relevant options and price range>
Best match: [PID] <name> - <why, citing price, rating, discount or attributes>
Also consider: [PID] <name> - <why it is a good alternative, e.g. cheaper or better rated> (up to 2 lines)
Note: <only if needed: missing information, out of stock, no exact match>"""

    USER_TEMPLATE = """User request: "{query}"
{constraints}
Search information: {search_info}

Retrieved products ({n} distinct products, best ranked first):
{products}"""

    def __init__(self, max_products: int = 8):
        self.max_products = max_products
        self._cache = {}

    # ------------------------------------------------------------------ LLM call
    @staticmethod
    def _client():
        from groq import Groq
        return Groq(api_key=os.environ.get("GROQ_API_KEY"))

    @staticmethod
    def _model():
        # llama-3.1-8b-instant was retired by Groq on 16/08/2026; gpt-oss-20b is its recommended replacement
        return os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b").strip('"')

    def _extra(self):
        """gpt-oss models reason before answering: keep the reasoning short (and fast)."""
        return {"reasoning_effort": "low"} if "gpt-oss" in self._model() else {}

    # ------------------------------------------------------------------ BASELINE
    def generate_response(self, user_query: str, retrieved_results: list, top_N: int = 20) -> str:
        """Baseline of the template: PID + title of the top N results and the generic prompt."""
        key = ("baseline", user_query, tuple(r.pid for r in retrieved_results[:top_N]))
        if key in self._cache:
            return self._cache[key]
        try:
            client = self._client()
            formatted_results = "\n".join(
                [f"- PID: {res.pid}, Title: {res.title}" for res in retrieved_results[:top_N]])
            prompt = self.PROMPT_TEMPLATE.format(retrieved_results=formatted_results, user_query=user_query)
            chat_completion = client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}], model=self._model(), extra_body=self._extra())
            generation = chat_completion.choices[0].message.content
            self._cache[key] = generation
            return generation
        except Exception as e:
            print(f"Error during RAG generation: {e}")
            return DEFAULT_ANSWER

    # ------------------------------------------------------------------ I1: context
    @staticmethod
    def _distinct(docs, n):
        """Keep the first n products with a different (title, brand, price)."""
        seen, out = set(), []
        for d in docs:
            k = ((d.title or "").lower(), (d.brand or "").lower(), d.selling_price)
            if k in seen:
                continue
            seen.add(k)
            out.append(d)
            if len(out) >= n:
                break
        return out

    @staticmethod
    def format_product(i, d) -> str:
        price = f"Rs {d.selling_price:,.0f}" if d.selling_price is not None else "price not stated"
        if d.actual_price and d.selling_price and d.actual_price > d.selling_price:
            price += f" (MRP Rs {d.actual_price:,.0f}, {d.discount:.0f}% off)" if d.discount else f" (MRP Rs {d.actual_price:,.0f})"
        rating = f"{d.average_rating:.1f}/5" if d.average_rating is not None else "no rating"
        details = d.product_details or {}
        attrs = "; ".join(f"{k}: {details[k]}" for k in KEY_DETAILS if details.get(k))
        desc = (d.description or "").strip().replace("\n", " ")
        if len(desc) > 200:
            desc = desc[:200].rsplit(" ", 1)[0] + "..."
        lines = [f"{i}. [{d.pid}] {d.title}",
                 f"   brand: {d.brand or 'not stated'} | category: {d.sub_category or '-'} | price: {price} | "
                 f"rating: {rating} | {'OUT OF STOCK' if d.out_of_stock else 'in stock'}"]
        if attrs:
            lines.append(f"   attributes: {attrs}")
        if desc:
            lines.append(f"   description: {desc}")
        return "\n".join(lines)

    def build_context(self, query, docs, meta):
        products = self._distinct(docs, self.max_products)
        mode = meta.get("mode", "and")
        if mode == "partial":
            info = (f"NO product contains all the words of the request. The products below contain only "
                    f"{meta.get('matched_terms')} of the {len(meta.get('terms', []))} search terms"
                    + (f"; words not found anywhere in the catalogue: {', '.join(meta['missing_terms'])}"
                       if meta.get("missing_terms") else "") + ".")
        else:
            info = f"{meta.get('total', len(docs))} products contain all the words of the request."
        cons = []
        c = meta.get("filters") or {}
        if c.get("max_price") is not None:
            cons.append(f"maximum price Rs {c['max_price']:.0f}")
        if c.get("min_price") is not None:
            cons.append(f"minimum price Rs {c['min_price']:.0f}")
        if c.get("min_rating") is not None:
            cons.append(f"minimum rating {c['min_rating']}")
        if c.get("in_stock"):
            cons.append("only products in stock")
        constraints = ("Constraints already applied as filters: " + ", ".join(cons)) if cons else ""
        # numbers the LLM tends to get wrong are computed here and given to it ready-made
        prices = [d.selling_price for d in products if d.selling_price is not None]
        ratings = [d.average_rating for d in products if d.average_rating is not None]
        if prices:
            info += f" Price range of the listed products: Rs {min(prices):,.0f} - Rs {max(prices):,.0f}."
        if ratings:
            info += f" Ratings of the listed products: {min(ratings):.1f} - {max(ratings):.1f}"
            info += f" ({len(products) - len(ratings)} without rating)." if len(ratings) < len(products) else "."
        blocks = []
        words = meta.get("term_words") or {}
        for i, d in enumerate(products, 1):
            block = self.format_product(i, d)
            if mode == "partial" and d.pid in (meta.get("terms_in") or {}):
                present = meta["terms_in"][d.pid]
                absent = [t for t in meta.get("terms", []) if t not in present]
                block += ("\n   query words in this product: " + (", ".join(words.get(t, t) for t in present) or "none")
                          + " | NOT in this product: " + (", ".join(words.get(t, t) for t in absent) or "none"))
            blocks.append(block)
        text = self.USER_TEMPLATE.format(
            query=query, constraints=constraints, search_info=info, n=len(products),
            products="\n".join(blocks))
        return text, products

    # ------------------------------------------------------------------ I3: deterministic answers
    @staticmethod
    def no_results_answer(query, meta):
        tips = []
        if meta.get("missing_terms"):
            tips.append("these words do not appear in any product: " + ", ".join(meta["missing_terms"]))
        if meta.get("filters"):
            tips.append("try removing some filters (price, rating, stock)")
        tips.append("use fewer or more general words, e.g. the product type and the gender")
        return (f"No product matches \"{query}\". " + "Suggestions: " + "; ".join(tips) + ".")

    @staticmethod
    def extractive_summary(products, meta):
        """Summary without LLM: best ranked, cheapest and best rated of the distinct products."""
        if not products:
            return "No products to summarise."
        best = next((d for d in products if not d.out_of_stock), products[0])
        priced = [d for d in products if d.selling_price is not None and not d.out_of_stock]
        rated = [d for d in products if d.average_rating is not None and not d.out_of_stock]
        prices = [d.selling_price for d in products if d.selling_price is not None]
        lines = []
        if meta.get("mode") == "partial":
            lines.append("Note: no exact match; these products contain only part of the request.")
        rng = f" between Rs {min(prices):,.0f} and Rs {max(prices):,.0f}" if prices else ""
        lines.append(f"Summary: {len(products)} distinct products shown{rng}.")
        lines.append(f"Best match: [{best.pid}] {best.title} - ranked first by the search engine"
                     + (f", rating {best.average_rating:.1f}" if best.average_rating else "") + ".")
        if priced:
            cheap = min(priced, key=lambda d: d.selling_price)
            if cheap.pid != best.pid:
                lines.append(f"Also consider: [{cheap.pid}] {cheap.title} - cheapest option (Rs {cheap.selling_price:,.0f}).")
        if rated:
            top = max(rated, key=lambda d: d.average_rating)
            if top.pid != best.pid:
                lines.append(f"Also consider: [{top.pid}] {top.title} - best rated ({top.average_rating:.1f}/5).")
        return "\n".join(lines)

    # ------------------------------------------------------------------ IMPROVED
    def generate_improved(self, user_query: str, docs: list, meta: dict) -> RagAnswer:
        """Improved RAG. ``docs``: ranked Documents; ``meta``: search information (mode, terms,
        matched_terms, missing_terms, total, filters)."""
        t0 = time.perf_counter()
        if not docs:
            return RagAnswer(self.no_results_answer(user_query, meta), "improved", "no_results",
                             (time.perf_counter() - t0) * 1000)
        context, products = self.build_context(user_query, docs, meta)
        key = ("improved", user_query, tuple(d.pid for d in products), meta.get("mode"))
        if key in self._cache:
            return self._cache[key]
        allowed = {d.pid for d in products}
        try:
            client = self._client()
            completion = client.chat.completions.create(
                model=self._model(), temperature=0.2, max_tokens=1500,  # includes the model's reasoning tokens
                messages=[{"role": "system", "content": self.SYSTEM_PROMPT},
                          {"role": "user", "content": context}],
                extra_body=self._extra())
            text = (completion.choices[0].message.content or "").strip()
            if not text:
                raise RuntimeError("empty answer from the LLM")
            cited = list(dict.fromkeys(PID_RE.findall(text.upper())))
            invalid = [p for p in cited if p not in allowed]
            plain = text.lower().replace("\u201c", '"').replace("\u201d", '"')
            no_fit = "no good products" in plain or plain.startswith("no exact match")
            rejected = ""
            if invalid:
                # hallucinated products -> show the deterministic summary instead
                outcome, rejected = "invalid_pids", text
                text = self.extractive_summary(products, meta) + \
                    "\n(The AI answer was discarded because it cited products that were not retrieved.)"
            elif not cited and not no_fit:
                # a recommendation that cannot be checked against the retrieved products
                outcome, rejected = "no_citation", text
                text = self.extractive_summary(products, meta) + \
                    "\n(The AI answer was discarded because it did not cite any retrieved product.)"
            else:
                outcome = "llm"
            ans = RagAnswer(text, "improved", outcome, (time.perf_counter() - t0) * 1000, context, cited, invalid,
                            rejected_text=rejected)
            self._cache[key] = ans
            return ans
        except Exception as e:
            print(f"Error during improved RAG generation: {e}")
            return RagAnswer(self.extractive_summary(products, meta) + "\n(AI summary not available: "
                             "showing an automatic summary.)", "improved", "fallback",
                             (time.perf_counter() - t0) * 1000, context)

    # ------------------------------------------------------------------ rendering
    @staticmethod
    def to_html(text: str, search_id=None) -> str:
        """Escape the answer, turn PIDs into links to the details page (tracked as 'rag'
        clicks), **bold** into <strong> and the labelled lines into a list."""
        if not text:
            return ""
        out = []
        for line in text.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            esc = html.escape(line.lstrip("-*• ").strip())
            esc = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", esc)
            esc = re.sub(r"^(Summary|Best match|Also consider|Note|No exact match|Best Product|Why|"
                         r"Alternative(?: \(optional\))?):", r"<strong>\1:</strong>", esc)
            esc = PID_RE.sub(lambda m: f'<a href="/doc_details?pid={m.group(0)}&search_id={search_id or ""}'
                                       f'&src=rag">{m.group(0)}</a>', esc)
            out.append(f"<li>{esc}</li>")
        return "<ul class='rag-list'>" + "".join(out) + "</ul>"
