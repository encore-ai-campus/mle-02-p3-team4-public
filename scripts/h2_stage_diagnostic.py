"""Versioned local-only H2 evidence diagnostic; never changes historical scoring."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

from no_api_retrieval import ROOT, read_local_connection
from lineage import config, graph, query_log, search, tracing

DIRECTED_CONTEXT = graph.EDGES_FROM.replace("WITH p, q, c, collect", "WITH p, q, c, x ORDER BY x.cid\nWITH p, q, c, collect")
SECONDARY_PER_BRIDGE = 2
SECONDARY_TOTAL = 16


def strict_match(groups, ranked):
    """Maximum matching: OR alternatives may substitute, never reuse an ID."""
    owners = {}
    def find(i, seen):
        for evidence in groups[i].split("|"):
            if evidence not in available or evidence in seen:
                continue
            seen.add(evidence)
            if evidence not in owners or find(owners[evidence], seen):
                owners[evidence] = i
                return True
        return False
    available = set(ranked)
    return sum(find(i, set()) for i in range(len(groups)))


def directed_chain(edges):
    if len(edges)<2 or any(not e.startswith("E:") or "|" in e or e.count(">")!=1 for e in edges):
        return None
    pairs = [e[2:].split(">") for e in edges]
    outgoing = dict(pairs)
    incoming = {b for _,b in pairs}
    starts = set(outgoing)-incoming
    if len(outgoing)!=len(pairs) or len(incoming)!=len(pairs) or len(starts)!=1:
        return None
    node = next(iter(starts))
    order = []
    while node in outgoing and len(order)<len(pairs):
        target=outgoing[node]
        order.append(f"E:{node}>{target}")
        node=target
    return order if len(order)==len(pairs) and node not in outgoing else None


def linked(row):
    prefix=f"{row['citing_id']}>{row['cited_id']}#"
    return any((s.get("cid") or "").startswith(prefix) and (s.get("text") or "").strip()
               for s in row.get("sentences",()))


def pull(session, question, variant=False, pack=False):
    """Only question enters the retriever; no benchmark identifiers or answers."""
    anchors,authors=search.link_entities(session,question)
    underlying=graph.fetch
    directed_stages=defaultdict(set)
    hop2_roots=set()
    scoped_rows={}
    def fetch(sess,stage,query,**params):
        original=underlying(sess,stage,query,**params)
        if stage=="hop2":
            hop2_roots.update(params["ids"])
            if variant:
                scoped=underlying(sess,"diagnostic_text_hop2",DIRECTED_CONTEXT,ids=params["ids"],strong=None)
                count=Counter()
                extras=[]
                for row in sorted(scoped,key=lambda r:(r["citing_id"],r["cited_id"])):
                    a=row["citing_id"]
                    if not set(row.get("labels") or ())&set(search.STRONG) and linked(row) and count[a]<SECONDARY_PER_BRIDGE:
                        extras.append(row)
                        count[a]+=1
                        if len(extras)==SECONDARY_TOTAL:
                            break
                original+=extras
        if stage in ("hop1_linked","hop1_seed","hop2","follow_up","hop_via_author"):
            for row in original:
                if linked(row):
                    edge=f"E:{row['citing_id']}>{row['cited_id']}"
                    directed_stages[stage].add(edge)
                    if pack and edge not in scoped_rows:
                        scoped_rows[edge]=row
        return original
    with patch.object(graph,"fetch",side_effect=fetch):
        evidence=search.graph_evidence(session,anchors,authors,[],[]) if anchors or authors else []
    raw_ids={e["id"] for e in evidence if e["kind"]!="path"}
    ranked=search.structural_rank(sorted(evidence,key=lambda row:row["id"]),anchors)
    ids=list(dict.fromkeys(e["id"] for e in ranked))
    ordinary_ranked=ids
    packed=[]
    if pack:
        from lineage.joint_paths import mix_bundles, normalized_anchors, pair_rank

        adj=defaultdict(list)
        for edge,row in scoped_rows.items():
            if edge not in raw_ids:
                continue
            a,b=row["citing_id"],row["cited_id"]
            adj[a].append({"anchor":a,"neighbor":b,"citing":a,"cited":b,"sentences":row["sentences"],
                           "title":row.get("cited"),"labels":row.get("labels")})
            adj[b].append({"anchor":b,"neighbor":a,"citing":a,"cited":b,"sentences":row["sentences"],
                           "title":row.get("citing"),"labels":row.get("labels")})
        linked_anchors=list(dict.fromkeys(normalized_anchors(question,search.ALIASES)+anchors))
        packed=pair_rank(question,linked_anchors,lambda keys:[r for key in keys for r in adj[key]])
        ids=mix_bundles(ids,packed)
    return {"pool":raw_ids,"ranked":ids,"ordinary_ranked":ordinary_ranked,"packed":packed,
            "linked":set().union(*directed_stages.values()),"hop2":directed_stages["hop2"],
            "hop2_roots":hop2_roots}


CORPUS="""
UNWIND $pairs AS p
MATCH (a:Paper {pid:p[0],project:$t})-[r:CITES]->(b:Paper {pid:p[1],project:$t})
OPTIONAL MATCH (x:CitationContext {project:$t})-[:FROM]->(a),(x)-[:ABOUT]->(b)
WHERE x.cid STARTS WITH a.pid+'>'+b.pid+'#' AND trim(coalesce(x.text,'')) <> ''
RETURN 'E:'+a.pid+'>'+b.pid AS id,r.labels AS labels,r.label_source AS source,count(DISTINCT x) AS contexts
"""


def diagnose(groups,inventory,pulled,k=45):
    expected=directed_chain(groups)
    if expected is None:
        return "not_chain_eligible"
    if not all(inventory.get(e,{}).get("contexts",0) for e in expected):
        return "absent_or_unlinked_in_db"
    if pulled is None:
        return "instrumentation_unavailable"
    if strict_match(expected,pulled["pool"])!=len(expected):
        return "outside_candidate_pool"
    if not set(expected)<=pulled["linked"]:
        return "candidate_without_scoped_context"
    if strict_match(expected,pulled["ranked"][:k])!=len(expected):
        return "outside_shown_k"
    # This is a post-hoc directed join, not evidence that the live engine emits a chain.
    return "all_joinable_and_shown"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connection",type=Path,required=True)
    args=parser.parse_args()
    from neo4j import GraphDatabase,READ_ACCESS
    d=read_local_connection(args.connection)
    endpoint=("127.0.0.1",int(d["uri"].rsplit(":",1)[1]))
    def guard(event,p):
        if event in ("socket.connect","socket.sendto") and p[1]!=endpoint:
            raise PermissionError("outside isolated DB")
        if event=="open" and isinstance(p[0],(str,bytes)) and Path(os.fsdecode(p[0])).name==".env":
            raise PermissionError("normal .env denied")
    sys.addaudithook(guard)
    cases={name:[q for filename in files for q in json.loads((ROOT/"data"/(filename+".json")).read_text())
                 if q["id"].startswith(("H1-","H2-")) and not q.get("path_metric_excluded")]
           for name,files in (("main",("hybrid_eval_v1","hybrid_eval_v2_2hop_extra")),("check2",("check_v2",)))}
    with patch.object(query_log,"write"),patch.object(tracing,"_get_client",return_value=None):
        with GraphDatabase.driver(d["uri"],auth=(d["user"],d["password"]),notifications_min_severity="OFF") as drv:
            with drv.session(database=d["database"],default_access_mode=READ_ACCESS) as s:
                results={}
                for q in (q for rows in cases.values() for q in rows):
                    question=q["question"]
                    packed=pull(s,question,pack=True)
                    ordinary={**packed,"ranked":packed["ordinary_ranked"],"packed":[]}
                    results[question]=ordinary,pull(s,question,True),packed
                keys=sorted({e for rows in cases.values() for q in rows for e in q["gold"] if e.startswith("E:")})
                rows=s.execute_read(lambda tx:tx.run(CORPUS,t=config.PROJECT_TAG,pairs=[e[2:].split(">") for e in keys]).data())
    inventory={r["id"]:r for r in rows}
    for name,questions in cases.items():
        for idx,mode in enumerate(("ordinary","text_diagnostic","same_pool_pair_packing")):
            counters=Counter()
            for q in questions:
                family=q["id"][:2]
                pulled=results[q["question"]][idx]
                counters[(family,"count")]+=1
                for k in (10,45):
                    counters[(family,f"strict_all_at_{k}")]+=strict_match(q["gold"],pulled["ranked"][:k])==len(q["gold"])
                if family=="H2":
                    counters[(family,diagnose(q["gold"],inventory,pulled))]+=1
            print(name,mode,{":".join(k):v for k,v in sorted(counters.items())})
    for q in cases["check2"]:
        if q["id"] not in ("H2-N03","H2-N08"):
            continue
        e=directed_chain(q["gold"])[-1]
        row=inventory[e]
        print(q["id"],{"labels":row["labels"],"label_source":row["source"],"contexts":row["contexts"],
                       "ordinary_allowlist":bool(set(row["labels"] or ())&set(search.STRONG)),
                       "stages":[{"bridge_considered":e[2:].split(">")[0] in a["hop2_roots"],
                                  "hop2":e in a["hop2"],"pool":e in a["pool"],"at45":e in a["ranked"][:45]}
                                 for a in results[q["question"]]]})
    print("ordinary_contexts_ordered_before_cap","ORDER BY x.cid" in graph.EDGES_FROM)


if __name__=="__main__":
    main()
