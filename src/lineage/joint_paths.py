"""Question-gated, source-backed two-hop ranker. No gold or model inputs."""
from collections import defaultdict
import re
import unicodedata

from . import citation_paths, graph

PREFIX, SLOTS, FANOUT = 3, 12, 10
INTENT = re.compile(r"지적한|비교한|비판한|개선한|사용한|적용한|소개한|확장한|인용한|제안한|기반으로 한|후속.{0,12}논문|논문의.{0,16}(?:논문|버전|모델)|(?:두|2)\s*(?:홉|단계)|\btwo[- ]hop\b", re.I)
WORD = re.compile(r"[a-z][a-z0-9]{2,}", re.I)
RELATIONS = (
    (r"한계|지적|비판|제약|비용|문제", ("critic", "limit", "expens", "cost", "overhead"), {"CRITIQUES"}),
    (r"비교|대조|차이|성능|능가", ("compar", "contrast", "outperform", "baselin"), {"COMPARES", "CONTRASTS", "OUTPERFORMS"}),
    (r"사용|구현|훈련|학습|적용|활용|모델", ("use", "train", "implement", "encod", "model"), {"USES"}),
    (r"확장|개선|기반|결합", ("extend", "adapt", "modif", "improv", "combin", "base"), {"EXTENDS"}),
    (r"발견|보고|주장|측정|근거", ("find", "report", "observ", "result"), {"CITES_FINDING"}),
)


def normalized_anchors(question, aliases):
    remainder = unicodedata.normalize("NFKC", question).casefold()
    found = []
    for name, pid in sorted(aliases.items(), key=lambda x: (-len(x[0]), x[0].casefold(), x[1])):
        parts = re.split(r"[-\s]+", unicodedata.normalize("NFKC", name).casefold())
        pattern = r"(?<![a-z0-9-])" + r"[-\s]+".join(map(re.escape, parts)) + r"(?![a-z0-9-])"
        found.extend((m.start(), pid) for m in re.finditer(pattern, remainder))
        remainder = re.sub(pattern, lambda m: " " * len(m.group()), remainder)
    return list(dict.fromkeys(pid for _, pid in sorted(found)))


def terms(s):
    stems, labels = [], set()
    for pattern, roots, kinds in RELATIONS:
        if re.search(pattern, s):
            stems.extend(roots)
            labels.update(kinds)
    return set(WORD.findall(s.lower())), tuple(stems), labels


def originals(e):
    prefix = f"{e['citing']}>{e['cited']}#"
    return [s["text"] for s in e.get("sentences", ())
            if s.get("cid", "").startswith(prefix) and (s.get("text") or "").strip()]


def strength(e, query):
    words, stems, labels = query
    tokens = set(WORD.findall(" ".join(originals(e)).lower()))
    title = set(WORD.findall((e.get("title") or "").lower()))
    return (3 * min(3, len(words & tokens))
            + 2 * min(3, sum(any(t.startswith(stem) for t in tokens) for stem in stems))
            + 2 * bool(labels.intersection(e.get("labels") or ())) + bool(words & title))


def pair_rank(question, anchors, fetch):
    cue = INTENT.search(question)
    if not cue or not anchors:
        return []
    anchors = tuple(dict.fromkeys(anchors))[:5]
    targets = set(anchors)
    first_terms, second_terms = terms(question[:cue.end()]), terms(question[cue.end():] or question)
    adj = defaultdict(list)

    def update(ids):
        for e in fetch(ids):
            if originals(e):
                adj[e["anchor"]].append(e)

    def forward(e):
        return e["anchor"] == e["citing"]

    def edge_id(e):
        return f"E:{e['citing']}>{e['cited']}"

    def select(edges, related, n):
        return sorted(edges, key=lambda e: (-int(e["neighbor"] in targets), -strength(e, related),
                                             -int(forward(e)), edge_id(e)))[:n]

    update(anchors)
    heads = [(order, e) for order, anchor in enumerate(anchors)
             for e in select(adj[anchor], first_terms, FANOUT)]
    update(sorted({e["neighbor"] for _, e in heads} - set(anchors)))
    options = []
    for order, e in heads:
        s1 = strength(e, first_terms)
        first_out = forward(e)
        for second in select([x for x in adj[e["neighbor"]]
                              if x["neighbor"] != e["anchor"] and forward(x) == first_out], second_terms, 6):
            s2 = strength(second, second_terms)
            pair = (edge_id(e), edge_id(second)) if first_out else (edge_id(second), edge_id(e))
            rank = (-int(second["neighbor"] in targets), -min(s1, s2), -min(s1+s2, 18), order, -int(first_out), pair)
            options.append((rank, e["neighbor"], pair))
    seen, mids, result = set(), set(), []
    for _, mid, pair in sorted(options):
        if pair in seen or mid in mids:
            continue
        seen.add(pair)
        mids.add(mid)
        result.append(pair)
        if len(result) == SLOTS // 2:
            break
    return result


def mix_bundles(base, pairs, cap=45, slots=SLOTS):
    initial = list(dict.fromkeys(base))
    result = initial[:min(cap, PREFIX)]
    promoted = 0
    for pair in pairs:
        if len(pair) != 2 or len(set(pair)) != 2:
            continue
        extra = [edge for edge in pair if edge not in result]
        if len(extra) + promoted > slots or len(extra) + len(result) > cap:
            continue
        result.extend(extra)
        promoted += len(extra)
    return list(dict.fromkeys(result + initial))[:cap]


def promote(session, question, linked, aliases, base, cache, cap, *, return_paths=False):
    if not INTENT.search(question):
        return (base[:cap], []) if return_paths else base[:cap]
    anchors = list(dict.fromkeys(normalized_anchors(question, aliases) + linked))
    cache = {} if cache is None else cache

    def fetch(ids):
        missing = [pid for pid in ids if pid not in cache]
        if missing:
            rows = graph.fetch(session, "joint_path_neighbors", citation_paths.NEIGHBORS, ids=missing)
            cache.update({pid: [] for pid in missing})
            for edge in rows:
                cache[edge["anchor"]].append(edge)
        return [e for pid in ids for e in cache[pid]]

    pairs = pair_rank(question, anchors, fetch)
    ranked = mix_bundles(base, pairs, cap=cap)
    if not return_paths:
        return ranked
    paths = [{"hops": [{"id": edge, "traversed_with_citation": True, "context_status": "linked"}
                       for edge in pair]} for pair in pairs if all(edge in ranked for edge in pair)]
    return ranked, paths
