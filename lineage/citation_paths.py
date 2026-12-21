"""질문의 이름에서 출발해 원문 연결이 있는 인용 경로 후보를 찾는다. 모델 호출 없음."""
from collections import defaultdict

from . import graph

# 양방향으로 이웃을 탐색하되 각 인용의 실제 방향은 절대로 바꾸지 않는다.
NEIGHBORS = """
UNWIND $ids AS anchor_id
MATCH (anchor:Paper {pid:anchor_id, project:$project})-[:CITES]-(neighbor:Paper {project:$project})
WITH DISTINCT anchor, neighbor
MATCH (anchor)-[rel:CITES]-(neighbor)
WITH anchor, neighbor, rel, startNode(rel) AS citing, endNode(rel) AS cited
OPTIONAL MATCH (ctx:CitationContext {project:$project})-[:FROM]->(citing),
               (ctx)-[:ABOUT]->(cited)
WITH anchor, neighbor, rel, citing, cited, ctx ORDER BY ctx.cid
WITH anchor, neighbor, rel, citing, cited,
     collect(CASE WHEN ctx.cid IS NOT NULL AND trim(coalesce(ctx.text, '')) <> ''
                  THEN {cid: ctx.cid, text: ctx.text} ELSE null END)[0..3] AS sentences
RETURN anchor.pid AS anchor, neighbor.pid AS neighbor,
       citing.pid AS citing, cited.pid AS cited, neighbor.title AS title,
       coalesce(rel.labels,[]) AS labels, sentences
"""

# 각 설정은 질의 길이 또는 골드 순서와 무관한 비용·다양성 경계다.
DEPTH, WIDTH, FANOUT, ANCHORS = 3, 24, 10, 6
PATH_EDGES = 18
SPECIFIC = {"CRITIQUES", "CONTRASTS", "OUTPERFORMS", "EXTENDS", "USES", "COMPARES", "CITES_FINDING"}


def link_score(edge, anchors, words, tokenize):
    original = " ".join(s["text"] for s in edge.get("sentences", ()))
    related = words.intersection(tokenize((edge.get("title") or "") + " " + original))
    return (int(edge["neighbor"] in anchors), int(bool(original)), len(related),
            int(bool(SPECIFIC.intersection(edge.get("labels") or ()))))


def bounded_paths(anchors, words, tokenize, fetch):
    """각 출발점의 첫 연결 경로를 분산한다. 순환 경로, 무증거 인용 단정은 만들지 않는다."""
    starts = tuple(dict.fromkeys(anchors))[:ANCHORS]
    targets = set(starts)
    walk = [((x,), (), (0, 0, 0)) for x in starts]
    output, visited = [], {}
    for _ in range(DEPTH):
        pending = sorted({nodes[-1] for nodes, _, _ in walk}.difference(visited))
        if pending:
            for pid in pending:
                visited[pid] = []
            for edge in fetch(pending):
                if edge["anchor"] in visited:
                    visited[edge["anchor"]].append(edge)
        proposals = []
        for nodes, hops, quality in walk:
            edges = [e for e in visited.get(nodes[-1], ()) if e["neighbor"] not in nodes]
            edges.sort(key=lambda e: (*(-v for v in link_score(e, targets, words, tokenize)), e["citing"], e["cited"]))
            for e in edges[:FANOUT]:
                _, cited_evidence, lexical, relation = link_score(e, targets, words, tokenize)
                new_quality = tuple(a + b for a, b in zip(quality, (cited_evidence, lexical, relation)))
                proposals.append((nodes + (e["neighbor"],), hops + (e,), new_quality))
        proposals.sort(key=lambda item: (
            -int(item[0][-1] in targets), -item[2][0], -item[2][1], -item[2][2], item[0],
            tuple((e["citing"], e["cited"]) for e in item[1]),
        ))
        walk = []
        family = defaultdict(int)
        for item in proposals:
            # 한 첫 연결이 전체 폭을 차지하지 못하게 한다.
            signature = item[0][:2]
            if family[signature] >= 2:
                continue
            family[signature] += 1
            walk.append(item)
            if len(walk) == WIDTH:
                break
        output.extend(walk)
    output.sort(key=lambda item: (
        -int(item[0][-1] in targets), -int(item[2][0] == len(item[1])),
        -int(len(item[1]) > 1), -item[2][1], -item[2][2], len(item[1]), item[0],
    ))
    return [{"paper_ids": list(nodes),
             "hops": [{"id": f"E:{e['citing']}>{e['cited']}", "citing": e["citing"], "cited": e["cited"],
                       "traversed_with_citation": e["anchor"] == e["citing"],
                       "sentences": e["sentences"], "context_status": "linked" if e["sentences"] else "unverified"}
                      for e in hops]}
            for nodes, hops, _ in output]


def get_paths(session, anchors, words, tokenize, cache=None):
    # A run-local cache is safe for a single fixed read-only benchmark instance.
    cache = {} if cache is None else cache
    def fetch(ids):
        pending = [pid for pid in ids if pid not in cache]
        if pending:
            rows = graph.fetch(session, "bounded_paths", NEIGHBORS, ids=pending)
            for pid in pending:
                cache[pid] = []
            for row in rows:
                cache[row["anchor"]].append(row)
        return [row for pid in ids for row in cache[pid]]

    return bounded_paths(anchors, words, tokenize, fetch)


def mix_path_ids(baseline, paths, *, head=PATH_EDGES, cap=45):
    """Reserve a bounded top window for paths; keep all other baseline candidates in order."""
    if head < 0 or cap < 0 or head > cap:
        raise ValueError("유효하지 않은 검색 상한")
    boosted = []
    if head:
        for path in paths:
            for hop in path["hops"]:
                if hop["id"] not in boosted:
                    boosted.append(hop["id"])
                if len(boosted) == head:
                    break
            if len(boosted) == head:
                break
    return list(dict.fromkeys(boosted + list(baseline)))[:cap]
