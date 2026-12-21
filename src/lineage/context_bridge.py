"""Context-first retrieval of genuine source-backed 2-hop citation bundles."""
from collections import defaultdict

from .joint_paths import RELATIONS, mix_bundles, normalized_anchors

CONTEXT_WINDOW = 2048
ROOT_LIMIT = 5
BUNDLE_LIMIT = 6

CONTEXTS = """
MATCH (a:Paper {project:$project})<-[:FROM]-(x:CitationContext {project:$project})-[:ABOUT]->(b:Paper {project:$project})
MATCH (a)-[:CITES]->(b)
WHERE x.cid STARTS WITH a.pid+'>'+b.pid+'#' AND trim(coalesce(x.text,'')) <> ''
WITH DISTINCT a,b,x ORDER BY x.cid,a.pid,b.pid
RETURN a.pid AS citing,b.pid AS cited,x.text AS text
"""


class ContextBridge:
    """In-memory source text TF-IDF supply and both actual directed adjacency maps."""
    def __init__(self, rows, index_factory):
        self.outgoing = defaultdict(set)
        self.incoming = defaultdict(set)
        self.document_count = 0

        def corpus():
            for row in rows:
                a,b = row["citing"],row["cited"]
                self.outgoing[a].add(b)
                self.incoming[b].add(a)
                self.document_count += 1
                yield f"E:{a}>{b}",row["text"]

        self.index = index_factory(corpus())

    def pairs(self, question, anchors):
        # Generic relationship vocabulary describes the query, never particular expected evidence.
        import re

        extra = sorted({word for pattern, roots, _ in RELATIONS
                        if re.search(pattern, question) for word in roots})
        terms = question + " " + " ".join(extra)
        ranks = {identity: rank for rank, identity in
                 enumerate(self.index.rank(terms, CONTEXT_WINDOW), start=1)}
        raw_support = set(self.index.rank(question, 256))
        anchor_order = tuple(dict.fromkeys(anchors))[:ROOT_LIMIT]
        targets = set(anchor_order)
        options = []

        def consider(root, mid, far, left, right, pos):
            if far == root or far == mid or left not in ranks or right not in ranks:
                return
            if left not in raw_support and right not in raw_support:
                return
            r1,r2 = ranks[left],ranks[right]
            # Worse-hop context rank is primary. Mark rankable candidates before taking any fanout.
            # RRF secondary is saturated and can never replace a missing second context.
            priority = (max(r1,r2), -int(far in targets), -(1/(60+r1) + 1/(60+r2)), pos,left,right)
            options.append((priority,mid,(left,right)))

        for pos,root in enumerate(anchor_order):
            for mid in self.outgoing.get(root, ()):
                first = f"E:{root}>{mid}"
                if mid == root or first not in ranks:
                    continue
                for far in self.outgoing.get(mid, ()):
                    consider(root,mid,far,first,f"E:{mid}>{far}",pos)
            for mid in self.incoming.get(root, ()):
                second = f"E:{mid}>{root}"
                if mid == root or second not in ranks:
                    continue
                for far in self.incoming.get(mid, ()):
                    consider(root,mid,far,f"E:{far}>{mid}",second,pos)
        used_pairs,used_mid,result = set(),set(),[]
        for _,mid,pair in sorted(options):
            if mid in used_mid or pair in used_pairs:
                continue
            used_mid.add(mid)
            used_pairs.add(pair)
            result.append(pair)
            if len(result) == BUNDLE_LIMIT:
                break
        return result

    def promote(self, question, linked, aliases, base, cap):
        anchors = normalized_anchors(question, aliases) + list(linked)
        if not anchors:
            return base[:cap], []
        pairs = self.pairs(question, anchors)
        ranked = mix_bundles(base,pairs,cap=cap)
        paths = [{"hops": [{"id": edge, "context_status": "linked", "traversed_with_citation": True}
                          for edge in pair]} for pair in pairs if all(edge in ranked for edge in pair)]
        return ranked, paths


def load_context_bridge(session, project, index_factory):
    """Caller supplies an explicitly isolated read-only session. No persisted index."""
    return session.execute_read(lambda tx: ContextBridge(tx.run(CONTEXTS,project=project), index_factory))
