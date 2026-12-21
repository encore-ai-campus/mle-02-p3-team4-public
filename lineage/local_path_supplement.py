"""Opt-in two-hop overlay for the isolated local citation viewer only."""
from collections import Counter, defaultdict
from itertools import zip_longest
import math
from pathlib import Path
import re
from time import monotonic

from lineage.local_path_demo import read_local_connection

CAP = 5
ROW_LIMIT = 30_000
TITLE_LIMIT = 2_000
DEADLINE_SECONDS = 6
CONTEXTS = """
MATCH (ctx:CitationContext {project:$project})-[:FROM]->(a:Paper {project:$project})
MATCH (ctx)-[:ABOUT]->(b:Paper {project:$project})
WHERE a.pid <> b.pid AND ctx.cid STARTS WITH a.pid + '>' + b.pid + '#'
  AND trim(coalesce(ctx.text, '')) <> ''
  AND EXISTS { MATCH (a)-[:CITES]->(b) }
RETURN DISTINCT a.pid AS a,b.pid AS b,ctx.cid AS cid,ctx.text AS text
LIMIT $limit
"""
TITLES = """
MATCH (p:Paper {project:$project})
RETURN p.pid AS pid,p.title AS title LIMIT $limit
"""


def question_anchors(question, titles, aliases):
    anchors, rest = [], question
    for name, pid in sorted(aliases.items(), key=lambda item: -len(item[0])):
        pattern = r'(?<![A-Za-z-])' + re.escape(name) + r'(?![A-Za-z-])'
        if re.search(pattern, rest):
            rest = re.sub(pattern, ' ', rest)
            if pid in titles and pid not in anchors:
                anchors.append(pid)
    for pid, title in sorted(titles.items()):
        if ((len(title) >= 30 and title.lower() in rest.lower())
                or re.search(r'(?<![\w.])' + re.escape(pid) + r'(?![\w.])', rest)):
            if pid not in anchors:
                anchors.append(pid)
    return anchors[:6]


def ranked_paths(anchors, words, titles, rows, tokenize, deadline):
    """Two independent citation directions, using pair-specific context only."""
    def check_time():
        if monotonic() >= deadline:
            raise TimeoutError("supplement budget exhausted")

    grouped = defaultdict(dict)
    for row in rows:
        check_time()
        a, b, cid = row['a'], row['b'], row['cid']
        if (a != b and a in titles and b in titles and cid.startswith(f'{a}>{b}#')
                and row['text'].strip()):
            grouped[a, b][cid] = row['text']
    freq = Counter()
    terms, contexts = {}, {}
    adj = (defaultdict(list), defaultdict(list))
    for (a, b), sentences in grouped.items():
        check_time()
        ctx = [{'cid': cid, 'text': sentences[cid]} for cid in sorted(sentences)[:3]]
        contexts[a,b] = ctx
        doc = set(tokenize(" ".join([titles[a], titles[b]] + [c['text'] for c in ctx])))
        terms[a,b] = doc & words
        freq.update(terms[a,b])
        adj[0][a].append((b, (a,b)))
        adj[1][b].append((a, (a,b)))

    weights = {w:math.log1p(len(contexts)/(1+freq[w])) for w in words}
    def weighted(tokens):
        return sum(weights[x] for x in sorted(tokens))

    lanes = []
    matched = set(anchors)
    for i, graph in enumerate(adj):
        proposals, cache = [], {}
        def best(node):
            if node not in cache:
                cache[node] = sorted(graph[node], key=lambda item: (
                    -weighted(terms[item[1]]), item[0]))[:128]
            return cache[node]
        for first in anchors:
            for middle, e in best(first):
                check_time()
                for last, f in best(middle):
                    if last == first:
                        continue
                    seq = (first, middle, last)
                    p, q = terms[e], terms[f]
                    key = (-len(matched.intersection(seq)), -weighted(p | q),
                           -min(weighted(p), weighted(q)), seq)
                    proposals.append((key, seq, e, f))
        lane = []
        for _, seq, e, f in sorted(proposals)[:CAP]:
            lane.append({
                'paper_ids': list(seq),
                'hops': [{
                    'id':f'E:{a}>{b}', 'citing':a, 'cited':b, 'context_status':'linked',
                    'traversed_with_citation':i==0, 'sentences':contexts[a,b],
                } for a,b in (e,f)],
            })
        lanes.append(lane)
    return [p for pair in zip_longest(*lanes) for p in pair if p][:CAP]


def load_supplement(connection: Path, question: str):
    """Read one explicit local snapshot. No ambient credentials or model calls."""
    from neo4j import GraphDatabase, Query, READ_ACCESS
    from lineage.config import PROJECT_TAG
    from lineage.search import ALIASES, tokenize

    if not question.strip() or len(question) > 400:
        raise ValueError("1~400자의 질문이 필요합니다.")
    data = read_local_connection(connection)
    deadline = monotonic() + DEADLINE_SECONDS
    with GraphDatabase.driver(data['uri'],auth=(data['user'],data['password']),
                              connection_timeout=2,max_transaction_retry_time=0,
                              notifications_min_severity='OFF') as driver:
        with driver.session(database=data['database'],default_access_mode=READ_ACCESS) as session:
            def get(query, limit):
                remain = deadline - monotonic()
                if remain <= 0:
                    raise TimeoutError("supplement budget exhausted")
                rows = session.run(Query(query,timeout=remain),project=PROJECT_TAG,limit=limit+1).data()
                if len(rows)>limit:
                    raise ValueError("supplement row limit")
                return rows
            titles = {r['pid']:r['title'] or '' for r in get(TITLES,TITLE_LIMIT)
                      if isinstance(r['pid'], str) and r['pid']}
            anchors = question_anchors(question,titles,ALIASES)
            if not anchors:
                return [],{}
            rows = get(CONTEXTS,ROW_LIMIT)
    paths = ranked_paths(anchors,set(tokenize(question)),titles,rows,tokenize,deadline)
    return paths,{pid:titles[pid] for p in paths for pid in p['paper_ids']}
