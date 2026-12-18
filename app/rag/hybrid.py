import math
import re
from collections import Counter
from statistics import fmean


def tokens(text):
    return re.findall(r"\w+(?:-\w+)*", text.casefold())


class BM25:
    def __init__(self, docs):
        self.terms = {k: Counter(tokens(text)) for k, text in docs.items()}
        self.avg = fmean(c.total() for c in self.terms.values()) if docs else 1
        df = Counter(term for c in self.terms.values() for term in c)
        self.idf = {t: math.log1p((len(docs) - n + 0.5) / (n + 0.5)) for t, n in df.items()}

    def search(self, question, limit=10):
        query = set(tokens(question)) & self.idf.keys()
        scores = {}
        for key, counts in self.terms.items():
            norm = 1.5 * (0.25 + 0.75 * counts.total() / self.avg)
            score = sum(self.idf[t] * counts[t] * 2.5 / (counts[t] + norm) for t in sorted(query))
            if score:
                scores[key] = score
        return sorted(scores, key=scores.get, reverse=True)[:limit]


def fuse(*rankings, offset=60):
    scores = Counter()
    for ranking in rankings:
        for rank, key in enumerate(dict.fromkeys(ranking), 1):
            scores[key] += 1 / (offset + rank)
    return sorted(scores, key=scores.get, reverse=True)
