#!/usr/bin/env python3
"""Read-only local H2 snapshot replay. Run from app root with .venv/bin/python.
Never connects to Neo4j or any provider. Scores candidate paths, not UI or answers.
This experiment is not imported by application code and does not change defaults.
"""
def main():
    import argparse,re,sys,json,time,math
    from pathlib import Path
    from collections import defaultdict,Counter
    from unittest.mock import patch
    from statistics import median
    sys.path.insert(0,"scripts")
    from load_neo4j import read_labels,read_expanded,build_rows
    from lineage import search
    from lineage.citation_paths import bounded_paths
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger",action="store_true")
    parser.add_argument("--router",choices=("fixed","literal"),default="fixed")
    args=parser.parse_args()
    route_pattern=re.compile(r"(?i)\b(?:multi[- ]?hop|2[- ]?hop|two hops?|two steps?|via)\b|멀티홉|두\s*(?:홉|단계)|2\s*(?:홉|단계)|거쳐|경유")
    pp,au,ee,cc=build_rows(*read_expanded(),read_labels()[0],"R2")
    print("snapshot",len(pp),len(ee),len(cc))
    titles={p["pid"]:p["title"] or "" for p in pp}; nbr=defaultdict(list); ctx=defaultdict(list)
    for c in cc:
     if c["text"].strip(): ctx[c["citing"],c["cited"]].append(c)
    docs={}; freq=Counter();
    for e in ee:
     a,b=e["citing"],e["cited"]; cs=sorted(ctx[a,b],key=lambda c:c["cid"])[:3]
     for x,y in ((a,b),(b,a)):
      nbr[x].append(dict(e,anchor=x,neighbor=y,title=titles[y],sentences=cs))
     if cs:
      s=set(search.tokenize(" ".join([titles[a],titles[b]]+[d["text"] for d in cs])))
      docs[(a,b)]=s; freq.update(s)
    def link(q):
     with patch.object(search.db,"fetch",side_effect=lambda a,b,c: [{"id":p,"title":t} for p,t in titles.items()] if b=="paper_titles" else []):
      return search.link_entities(None,q)[0]
    def score(p,words):
     return sum(math.log1p(len(docs)/(1+freq[w])) for w in p&words)
    def pool(ids,words,mode,h1):
     work=0
     def fetch(ids, direction=None):
      nonlocal work
      all=[e for i in ids for e in nbr[i]]; work+=len(all)
      return all if direction is None else [e for e in all if (e["anchor"]==e["citing"])==direction and e["sentences"]]
     if mode=="base" or h1:
      return [(tuple(h["id"] for h in p["hops"]), all(h["traversed_with_citation"] and h["sentences"] for h in p["hops"])) for p in bounded_paths(ids,words,search.tokenize,fetch)],work
     lanes=[]
     for direction in (True,False):
      if mode=="split":
       paths=bounded_paths(ids,words,search.tokenize,lambda i:fetch(i,direction))
       lane=[(tuple(h["id"] for h in p["hops"]),direction) for p in paths if len(p["hops"])==2]
      else:
       paths=[]
       def shortlist(n):
        es=fetch([n],direction)
        return sorted(es,key=lambda e:(-score(docs[(e["citing"],e["cited"])],words),e["neighbor"]))[:128]
       for a in ids[:6]:
        for e in shortlist(a):
         m=e["neighbor"]; p=docs[(e["citing"],e["cited"])]
         for f in shortlist(m):
          z=f["neighbor"]
          if z==a:continue
          q=docs[(f["citing"],f["cited"])]
          ids2=tuple("E:"+x["citing"]+">"+x["cited"] for x in (e,f))
          key=(-len({a,m,z}&set(ids)), -score(p|q,words),-min(score(p,words),score(q,words)), (a,m,z))
          paths.append((key,ids2))
       lane=[(es,direction) for _,es in sorted(paths)[:24]]
      lanes.append(lane)
     from itertools import zip_longest
     return [p for pair in zip_longest(*lanes) for p in pair if p],work
    for name,h1 in [("hybrid_eval_v2_2hop_extra",False),("check_v2",False),("check_v2",True),("heldout_v1",False),("heldout_v1",True)]:
     rows=json.loads(Path(f"data/{name}.json").read_text())
     cases=[r for r in rows if len(r.get("gold",[]))==(1 if h1 else 2) and all(g.startswith("E:") and "|" not in g for g in r["gold"]) and len({a for g in r["gold"] for a in g[2:].split(">")})==(2 if h1 else 3)]
     ledger={}
     for mode in ("base","split","contextjoin"):
      ranks=[]; ms=[]; work=[]
      for r in cases:
       q=r["question"]; ids=link(q); words=set(search.tokenize(q)); t=time.perf_counter(); p,w=pool(ids,words,mode,h1 if args.router=="fixed" else not route_pattern.search(q))
       rr=next((i for i,(edgeids,valid) in enumerate(p,1) if valid and set(edgeids)==set(r["gold"])),0)
       ledger.setdefault(r["id"],{})[mode]=rr; ranks.append(rr);ms.append(1000*(time.perf_counter()-t));work.append(w)
      print(name,h1,mode,"n",len(cases),"candidate/top5",sum(x>0 for x in ranks),sum(0<x<=5 for x in ranks),"median_ms",round(median(ms),2),"median/max rows",median(work),max(work))
     if args.ledger:
      for case_id,result in sorted(ledger.items()):
       print(json.dumps(dict(id=case_id, dataset=name, split="dev" if name=="hybrid_eval_v2_2hop_extra" else "heldout", hop=1 if h1 else 2, baseline_hit=0<result["base"]<=5, candidate_hit=0<result["contextjoin"]<=5)))

if __name__ == '__main__':
    main()
