import json
from typing import Dict

from myapp.search.objects import Document


def load_corpus(path) -> Dict[str, Document]:
    """
    Load the JSON dataset and return a dictionary pid -> Document, used to display results,
    the details page, statistics, etc. (the index itself lives in algorithms.SearchIndex).
    json.load is used instead of pandas.read_json: it is faster and keeps every field
    (prices, crawled_at) exactly as in the file; the Document validators parse them.
    """
    with open(path, encoding="utf-8") as f:
        raw_docs = json.load(f)
    corpus = {}
    for raw in raw_docs:
        doc = Document(**raw)
        corpus[doc.pid] = doc
    return corpus
