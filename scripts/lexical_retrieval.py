"""Sparse TF-IDF cosine over stored evidence (no embeddings, model or package install)."""
from array import array
from collections import Counter, defaultdict
import math
import re
import unicodedata


def features(text):
    normalized = unicodedata.normalize("NFC", text).casefold()
    words = re.findall(r"[^\W_]+", normalized)
    counts = Counter()
    for word in words:
        counts["w:" + word] += 1
        counts.update("g:" + word[i:i + 3] for i in range(max(0, len(word) - 2)))
    return counts


class SparseCosine:
    """Postings store only features present per evidence row, not a dense corpus matrix."""

    def __init__(self, rows):
        self.identities = []
        self.postings = {}
        for identity, text in rows:
            idx = len(self.identities)
            self.identities.append(identity)
            for term, count in features(text).items():
                indices, weights = self.postings.setdefault(term, (array("I"), array("f")))
                indices.append(idx)
                weights.append(1 + math.log(count))
        indexes_count = len(self.identities)
        norms = array("d", [0]) * indexes_count
        self.idf = {}
        for term, (indices, weights) in self.postings.items():
            idf = self.idf[term] = 1 + math.log((indexes_count + 1) / (len(indices) + 1))
            for offset, idx in enumerate(indices):
                weight = weights[offset] * idf
                weights[offset] = weight
                norms[idx] += weight * weight
        norms = [math.sqrt(n) for n in norms]
        for indices, weights in self.postings.values():
            for offset, idx in enumerate(indices):
                weights[offset] /= norms[idx]

    def rank(self, text, cap):
        query = {term: (1 + math.log(tf)) * self.idf[term]
                 for term, tf in features(text).items() if term in self.idf}
        norm = math.sqrt(sum(weight * weight for weight in query.values()))
        if not norm:
            return []
        scores = defaultdict(float)
        for term, weight in query.items():
            indexes, weights = self.postings[term]
            for idx, corpus_weight in zip(indexes, weights):
                scores[idx] += weight * corpus_weight / norm
        by_id = defaultdict(float)
        for idx, score in scores.items():
            identity = self.identities[idx]
            by_id[identity] = max(by_id[identity], score)
        return sorted(by_id, key=lambda identity: (-by_id[identity], identity))[:cap]


CITATION_ROWS = """
MATCH (a:Paper {project:$project})<-[:FROM]-(x:CitationContext {project:$project})-[:ABOUT]->(b:Paper {project:$project}),
      (a)-[:CITES]->(b)
WHERE x.cid IS NOT NULL AND trim(coalesce(x.text,'')) <> ''
WITH DISTINCT a,b,x ORDER BY x.cid,a.pid,b.pid
RETURN 'E:'+a.pid+'>'+b.pid AS id, coalesce(a.title,'')+' '+coalesce(b.title,'')+' '+x.text AS text
"""
BODY_ROWS = """
MATCH (p:Paper {project:$project})-[:HAS_PAGE]->(:Page {project:$project})-[:HAS_CHUNK]->(c:Chunk {project:$project})
WHERE c.chunk_id IS NOT NULL AND trim(coalesce(c.text,'')) <> ''
WITH DISTINCT p,c ORDER BY c.chunk_id
RETURN 'C:'+c.chunk_id AS id, coalesce(p.title,'')+' '+c.text AS text
"""


def build_indexes(session, project):
    def build(tx, query):
        return SparseCosine((row["id"], row["text"]) for row in tx.run(query, project=project))
    return (session.execute_read(build, CITATION_ROWS), session.execute_read(build, BODY_ROWS))


def rrf(left, right, cap):
    """Two fixed ranked lists, equal-weight RRF with k=60."""
    scores = defaultdict(float)
    for order in (left, right):
        for rank, identity in enumerate(dict.fromkeys(order), start=1):
            scores[identity] += 1 / (60 + rank)
    return sorted(scores, key=lambda identity: (-scores[identity], identity))[:cap]
