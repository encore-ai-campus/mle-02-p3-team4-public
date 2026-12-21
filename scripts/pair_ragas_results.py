"""Pair stored RAGAS scores by frozen question ID; never run inference."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

METRICS = ("faithfulness", "answer_relevancy")
TERMINAL = {"answered", "partial", "held", "withheld", "out_of_scope", "blocked_input",
            "blocked", "blocked_output", "blocked_document", "error", "unavailable"}

def index(rows, label):
    result = {}
    for row in rows:
        key = row["id"]
        if not isinstance(key,str) or not re.fullmatch(r"[A-Za-z0-9_-]+",key) or key in result:
            raise ValueError(f"duplicate or invalid ID in {label}")
        result[key] = row
    return result

def pair(manifest, terminals_a, terminals_b, scores_a, scores_b, hops):
    declared = index(manifest,"manifest")
    typed = {k: v.get("hop", k.split("-",1)[0]) for k,v in declared.items()}
    selected = {k for k in typed if typed[k] in hops}
    if not selected:
        raise ValueError("no matching frozen cases")
    if set(hops)-{typed[k] for k in selected}:
        raise ValueError("requested hop not found in manifest")
    arms=[]
    for i,(outcomes,scores) in enumerate(((terminals_a,scores_a),(terminals_b,scores_b)),1):
        terminals=index(outcomes,f"terminal arm {i}")
        if set(terminals)-set(declared) or selected-set(terminals):
            raise ValueError(f"terminal IDs missing or outside manifest in arm {i}")
        statuses={key:terminals[key]["status"] for key in selected}
        if any(st not in TERMINAL for st in statuses.values()):
            raise ValueError(f"unrecognized terminal status in arm {i}")
        observed=index(scores,f"scores arm {i}")
        if set(observed)-selected:
            raise ValueError(f"score IDs outside selected manifest in arm {i}")
        by_metric={m:{} for m in METRICS}
        for case,row in observed.items():
            for metric in METRICS:
                value=row.get(metric)
                if value is None:
                    continue
                if type(value) not in (int,float) or not 0<=value<=1 or not math.isfinite(value):
                    raise ValueError(f"invalid {metric} score in arm {i}")
                if statuses[case] != "answered":
                    raise ValueError(f"scored non-answered question in arm {i}")
                by_metric[metric][case]=value
        arms.append((statuses,by_metric))
    def mean(values):
        return statistics.mean(values) if values else None
    def report(ids):
        a,b=arms
        result={"requested":len(ids),"transitions":dict(sorted(Counter(
            a[0][k]+"->"+b[0][k] for k in ids).items())),"metrics":{}}
        for m in METRICS:
            xa,xb=a[1][m],b[1][m]
            one=sorted(ids & xa.keys());two=sorted(ids & xb.keys())
            both=sorted(set(one)&set(two))
            result["metrics"][m]={"a_scored_mean":mean([xa[k] for k in one]),
                                  "b_scored_mean":mean([xb[k] for k in two]),
                                  "a_scored":len(one),"b_scored":len(two),
                                  "a_answered_missing":sum(a[0][k]=="answered" and k not in xa for k in ids),
                                  "b_answered_missing":sum(b[0][k]=="answered" and k not in xb for k in ids),
                                  "paired_n":len(both),
                                  "paired_a":mean([xa[k] for k in both]),
                                  "paired_b":mean([xb[k] for k in both]),
                                  "paired_delta":mean([xb[k]-xa[k] for k in both])}
        return result
    return {"kind":"stored_pair_not_live_or_causal","all":report(selected),
            "by_hop":{h:report({k for k in selected if typed[k]==h}) for h in hops}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("--manifest-extra",type=Path,action="append",default=[])
    p.add_argument("inference",type=Path,help="saved inference with runs[].rows")
    p.add_argument("scores_a",type=Path)
    p.add_argument("scores_b",type=Path)
    p.add_argument("--inference-b",type=Path)
    p.add_argument("--run-a",type=int,default=1)
    p.add_argument("--run-b",type=int)
    p.add_argument("--hops",nargs="+",default=["H1","H2"])
    a=p.parse_args()
    provenance={}
    def read(path,label):
        raw=path.read_bytes()
        provenance[label]=hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    def run(doc,n):
        if not 1<=n<=len(doc["runs"]):
            raise ValueError("run number out of range")
        return doc["runs"][n-1]["rows"]
    try:
        manifest=read(a.manifest,"manifest")
        for i,path in enumerate(a.manifest_extra,1):
            manifest += read(path,f"manifest_extra_{i}")
        inf_a=read(a.inference,"inference_a")
        inf_b=read(a.inference_b or a.inference,"inference_b")
        nb=a.run_b if a.run_b is not None else (1 if a.inference_b else 2)
        output=pair(manifest,run(inf_a,a.run_a),run(inf_b,nb),
                    read(a.scores_a,"scores_a")["rows"],read(a.scores_b,"scores_b")["rows"],a.hops)
    except (ValueError, TypeError, KeyError, OSError) as e:
        p.exit(2,f"Cannot pair stored results: {e}\n")
    output["input_sha256"]=provenance
    output["runs"]={"a":a.run_a,"b":nb}
    print(json.dumps(output,indent=2))

if __name__=="__main__":
    main()
