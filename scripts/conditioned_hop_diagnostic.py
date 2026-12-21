"""Bounded, source-grounded first-hop-conditioned local retrieval experiment."""
import argparse
from collections import Counter, defaultdict
import json
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

from h2_stage_diagnostic import directed_chain, pull, strict_match
from no_api_retrieval import ROOT, read_local_connection
from lexical_retrieval import features
from lineage import config, query_log, search, tracing
from lineage.joint_paths import INTENT, RELATIONS, mix_bundles, normalized_anchors
import re

SOURCE = """
MATCH (a:Paper {project:$t})<-[:FROM]-(x:CitationContext {project:$t})-[:ABOUT]->(b:Paper {project:$t})
MATCH (a)-[:CITES]->(b)
WHERE x.cid STARTS WITH a.pid+'>'+b.pid+'#' AND trim(coalesce(x.text,'')) <> ''
WITH DISTINCT a,b,x ORDER BY x.cid
RETURN a.pid AS a,b.pid AS b,x.cid AS cid,x.text AS text
"""


def edge_id(a,b):
    return f"E:{a}>{b}"


class ContextIndex:
    def __init__(self, rows):
        self.outgoing=defaultdict(set)
        self.incoming=defaultdict(set)
        self.rows=defaultdict(list)
        freq=Counter()
        count=0
        prepared=[]
        for r in rows:
            a,b,cid=r["a"],r["b"],r["cid"]
            if not cid.startswith(f"{a}>{b}#") or not r["text"].strip():
                continue
            bag=features(r["text"])
            if not bag:
                continue
            freq.update(bag.keys())
            count+=1
            self.outgoing[a].add(b)
            self.incoming[b].add(a)
            prepared.append((edge_id(a,b),cid,bag))
        self.idf={term:1+math.log((count+1)/(n+1)) for term,n in freq.items()}
        for e,cid,bag in prepared:
            self.rows[e].append((cid,self.vector(bag)))

    def vector(self, bag):
        v={key:(1+math.log(n))*self.idf[key] for key,n in bag.items() if key in self.idf}
        norm=math.sqrt(sum(x*x for x in v.values()))
        return {k:x/norm for k,x in v.items()} if norm else {}

    @staticmethod
    def dot(a,b):
        return sum(a[k]*b.get(k,0) for k in a)

    def best(self,e,q,first=None):
        scores=[]
        for cid,vec in self.rows[e]:
            q_score=self.dot(q,vec)
            total=q_score if first is None else .65*q_score+.35*self.dot(first,vec)
            scores.append((-total,cid,vec))
        s,cid,vec=min(scores,key=lambda r:r[:2])
        return -s,cid,vec

    def retrieve(self,question,anchors,conditioned=False,seed_cap=10,require_intent=True):
        anchors=list(dict.fromkeys(anchors))[:5]
        info={"began":False,"anchors":anchors,"seeds":set(),"raw_pairs":set(),"pairs":[],"edges":set()}
        if not anchors or (require_intent and not INTENT.search(question)):
            return info
        cue_words=sorted({stem for pattern,stems,_ in RELATIONS if re.search(pattern,question) for stem in stems})
        q=self.vector(features(question+" "+" ".join(cue_words)))
        if not q:
            return info
        info["began"]=True
        q_cache={}
        def for_question(e):
            if e not in q_cache:
                q_cache[e]=self.best(e,q)
            return q_cache[e]

        results=[]
        for root_pos,root in enumerate(anchors):
            first=[]
            for reversed_walk,neighbors in ((False,self.outgoing[root]),(True,self.incoming[root])):
                for bridge in neighbors:
                    e=edge_id(bridge,root) if reversed_walk else edge_id(root,bridge)
                    score,cid,vec=for_question(e)
                    if score>0:
                        first.append((-score,e,bridge,reversed_walk,cid,vec))
            first.sort(key=lambda x:x[:5])
            for first_neg,e1,bridge,reverse,cid1,first_vec in first[:seed_cap]:
                info["seeds"].add(e1)
                seconds=[]
                neighbors=self.incoming[bridge] if reverse else self.outgoing[bridge]
                for tail in neighbors:
                    if tail in (root,bridge):
                        continue
                    e2=edge_id(tail,bridge) if reverse else edge_id(bridge,tail)
                    q2=for_question(e2)[0]
                    if q2<=0:
                        continue
                    s2,cid2,_=self.best(e2,q,first_vec) if conditioned else for_question(e2)
                    pair=((e2,cid2),(e1,cid1)) if reverse else ((e1,cid1),(e2,cid2))
                    key=(-int(tail in anchors),-min(-first_neg,s2),-(-first_neg+s2),root_pos,pair)
                    seconds.append((key,bridge,pair))
                results.extend(sorted(seconds)[:4])
        info["raw_pairs"]={tuple(e for e,_ in pair) for _,_,pair in results}
        used=set()
        for _,bridge,pair in sorted(results):
            if bridge in used:
                continue
            used.add(bridge)
            info["pairs"].append(pair)
            info["edges"].update(e for e,_ in pair)
            if len(used)==6:
                break
        return info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--connection",required=True,type=Path)
    a=p.parse_args()
    d=read_local_connection(a.connection)
    endpoint=("127.0.0.1",int(d["uri"].rsplit(":",1)[1]))
    def guard(event,x):
        if event in ("socket.connect","socket.sendto") and x[1]!=endpoint:
            raise PermissionError("isolated DB only")
        if event=="socket.getaddrinfo" and x[0] not in ("127.0.0.1",b"127.0.0.1"):
            raise PermissionError("isolated DB only")
        if event=="open" and isinstance(x[0],(str,bytes)) and Path(os.fsdecode(x[0])).name==".env":
            raise PermissionError("normal .env disabled")
    sys.addaudithook(guard)
    from neo4j import GraphDatabase,READ_ACCESS
    suites={n:[q for f in fs for q in json.loads((ROOT/"data"/(f+".json")).read_text())
               if q["id"].startswith(("H1-","H2-")) and not q.get("path_metric_excluded")]
            for n,fs in (("main",("hybrid_eval_v1","hybrid_eval_v2_2hop_extra")),("check2",("check_v2",)))}
    with patch.object(query_log,"write"),patch.object(tracing,"_get_client",return_value=None):
        with GraphDatabase.driver(d["uri"],auth=(d["user"],d["password"]),notifications_min_severity="OFF") as drv:
            with drv.session(database="neo4j",default_access_mode=READ_ACCESS) as s:
                index=s.execute_read(lambda tx:ContextIndex(tx.run(SOURCE,t=config.PROJECT_TAG)))
                print(json.dumps({"scoped_edges":len(index.rows)}),file=sys.stderr,flush=True)
                cache={}
                for cases in suites.values():
                    for q in cases:
                        question=q["question"]
                        if question not in cache:
                            base=pull(s,question)
                            a,_=search.link_entities(s,question)
                            anchors=list(dict.fromkeys(normalized_anchors(question,search.ALIASES)+a))
                            cache[question]=base,[index.retrieve(question,anchors,cond,k,gate) for cond,k,gate in
                                                   ((False,10,True),(True,10,True),(True,20,True),(True,20,False))]
    report={}
    for name,cases in suites.items():
        for mode,idx in (("baseline",None),("query_only",0),("conditioned",1),("conditioned_wide",2),("exploratory_anchor_gate",3)):
            totals=defaultdict(Counter)
            for q in cases:
                base,variants=cache[q["question"]]
                target=q["gold"]
                f=q["id"][:2]
                t=totals[f]
                t["questions"]+=1
                ranked=base["ranked"]
                pool=set(base["pool"])
                trial=variants[idx] if idx is not None else None
                if trial is not None:
                    ids=[tuple(e for e,_ in pair) for pair in trial["pairs"]]
                    ranked=mix_bundles(ranked,ids)
                    pool.update(trial["edges"])
                    t["retrieval_fired"]+=trial["began"]
                for k in (10,45):
                    t[f"strict_all_at{k}"]+=strict_match(target,ranked[:k])==len(target)
                chain=directed_chain(target)
                if f=="H2" and chain and set(chain)<=index.rows.keys():
                    t["eligible_directed"]+=1
                    if not set(chain)<=pool:
                        t["chain_pool_missing"]+=1
                        if trial is not None:
                            t["missing_chain_no_first_seed"]+=not bool({chain[0],chain[-1]}&trial["seeds"])
                            if not trial["began"]:
                                t["missing_chain_route_inactive"]+=1
                            elif not {chain[0][2:].split(">")[0],chain[-1].split(">")[-1]}&set(trial["anchors"]):
                                t["missing_chain_endpoint_not_anchored"]+=1
                    elif not set(chain)<=set(ranked[:45]):
                        t["chain_cutoff"]+=1
                    else:
                        t["all_directed_edges_at45"]+=1
                    if trial is not None:
                        t["scoped_pair_before_bundle_cutoff"]+=tuple(chain) in trial["raw_pairs"]
                        t["one_scoped_pair_at45"]+=any(set(chain)=={e for e,_ in p}<=set(ranked[:45])
                                                      for p in trial["pairs"])
            report[f"{name}_{mode}"]={k:dict(v) for k,v in totals.items()}
    print(json.dumps(report,sort_keys=True))


if __name__=="__main__":
    main()
