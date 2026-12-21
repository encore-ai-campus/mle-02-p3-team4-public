"""Preregistered local-only E5/MiniLM comparison; gold never enters retrieval."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import os
import re
from pathlib import Path
import sys
import time
from unittest.mock import patch

from h2_stage_diagnostic import directed_chain,strict_match
from lexical_retrieval import CITATION_ROWS,SparseCosine,rrf
from local_semantic_full import infer
from local_semantic_rerank import CpuMiniLM,EDGE_TEXTS,sha256
from no_api_retrieval import FILES,ROOT,read_local_connection
from lineage import config,query_log,search,tracing
from lineage.joint_paths import mix_bundles,normalized_anchors

REV = "d1d99a1efae6779390caba937d92c54b5bc70e51"
WEIGHT_SHA = "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88"
E5_TOKENIZER_SHA = "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"
CHALLENGE_SHA = "58e0ad3b6dccb64fd1d22a7582edec2ac70b55f6b0cdf90c8acb81ad66467114"
GOLD_SHA = "1c92b830e01b3e317d64af8b7ef3482b6f4f53e2a0826d38eb1e1dddcc61c74d"
OUT = ROOT/"data_private/local_validation"
LIMIT=45


def digest(data):
    return hashlib.sha256(json.dumps(data,ensure_ascii=False,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def max_end(tok,text,limit,prefix=""):
    tok.enable_truncation(max_length=limit)
    encoded=tok.encode(prefix+text)
    ends=[end-len(prefix) for (_,end),special in zip(encoded.offsets,encoded.special_tokens_mask)
          if not special and end>len(prefix)]
    return max(ends,default=0)


def common_span(text,mini,e5,prefix):
    end=min(max_end(mini,text,128),max_end(e5,text,128,prefix))
    return text[:end]


class E5:
    def __init__(self,model,tokenizer,tokenizer_hash,expected_model_hash):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer
        ort.disable_telemetry_events()
        if sha256(tokenizer)!=tokenizer_hash or sha256(model)!=expected_model_hash:
            raise ValueError("model/tokenizer pin mismatch")
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=4
        opts.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(model),sess_options=opts,providers=["CPUExecutionProvider"])
        self.input_names={x.name for x in self.session.get_inputs()}
        if not {"input_ids","attention_mask"}<=self.input_names<={"input_ids","attention_mask","token_type_ids"}:
            raise ValueError("input contract mismatch")
        self.output_name=self.session.get_outputs()[0].name
        self.tokenizer=Tokenizer.from_file(str(tokenizer))
        pad=self.tokenizer.padding
        if not pad:
            pad={"pad_id":self.tokenizer.token_to_id("<pad>"),"pad_token":"<pad>"}
        if pad["pad_id"] is None or self.tokenizer.token_to_id(pad["pad_token"])!=pad["pad_id"]:
            raise ValueError("padding mismatch")
        self.tokenizer.enable_padding(pad_id=pad["pad_id"],pad_token=pad["pad_token"])
        self.np=np
        self.truncated=Counter()

    def encode(self,texts,limit):
        self.tokenizer.enable_truncation(max_length=limit)
        result=[]
        for start in range(0,len(texts),24):
            batch=self.tokenizer.encode_batch(texts[start:start+24])
            self.truncated[limit]+=sum(bool(e.overflowing) for e in batch)
            result.extend(infer(self,batch))
            if start and start%1920==0:
                print(json.dumps({"e5_limit":limit,"done":start,"planned":len(texts)}),file=sys.stderr,flush=True)
        return result


def connections(ids):
    adj=defaultdict(lambda:(set(),set()))
    for e in ids:
        a,b=e[2:].split(">",1)
        adj[a][0].add(b); adj[b][1].add(a)
    return adj


def graph_pairs(anchors,adj,lex):
    order={e:i for i,e in enumerate(lex)}
    def pick(examples,n):
        return sorted(examples,key=lambda row:(order.get(row[0],10**9),row[0]))[:n]
    seen={}
    for root in anchors[:5]:
        for direction in (0,1):
            for first,mid in pick(((f"E:{root}>{p}" if direction==0 else f"E:{p}>{root}",p)
                                  for p in adj[root][direction] if p!=root),4):
                for second,tail in pick(((f"E:{mid}>{p}" if direction==0 else f"E:{p}>{mid}",p)
                                         for p in adj[mid][direction] if p not in (root,mid)),6):
                    pair=(first,second) if direction==0 else (second,first)
                    key=(max(order.get(x,10**9) for x in pair),-int(tail in anchors),pair)
                    seen[pair]=(key,mid)
    return [(edges,value[1]) for edges,value in sorted(seen.items(),key=lambda item:item[1])[:60]]


def prepare(session,questions):
    def load(tx):
        return SparseCosine((row["id"],row["text"]) for row in tx.run(CITATION_ROWS,project=config.PROJECT_TAG))
    index=session.execute_read(load)
    universe=frozenset(index.identities)
    if (len(index.identities),len(universe))!=(23168,11492):
        raise ValueError("corpus cardinality differs")
    adj=connections(universe)
    results={}
    for q in questions:
        old,authors=search.link_entities(session,q)
        anchors=list(dict.fromkeys(normalized_anchors(q,search.ALIASES)+old))
        candidates=search.graph_evidence(session,old,authors,[],[]) if old or authors else []
        structure=[e["id"] for e in search.structural_rank(sorted(candidates,key=lambda x:x["id"]),old)
                   if e["id"] in universe]
        ordered=index.rank(q,len(universe))
        pool=rrf(list(dict.fromkeys(structure))[:LIMIT],ordered[:LIMIT],90)
        pairs=graph_pairs(anchors,adj,ordered)
        results[q]={"graph":pool,"word":[],"pairs":pairs}
    expanded={q:{**x,"graph":list(dict.fromkeys(x["graph"]+[e for pair,_ in x["pairs"] for e in pair]))}
              for q,x in results.items()}
    wanted=sorted({edge for item in expanded.values() for edge in item["graph"]})
    pairs=[e[2:].split(">") for e in wanted]
    query=EDGE_TEXTS.replace("AS texts","AS texts, collect(s.cid)[0..$count] AS cids")
    texts,refs={},{}
    for start in range(0,len(pairs),250):
        batch=pairs[start:start+250]
        rows=session.execute_read(lambda tx:tx.run(query,t=config.PROJECT_TAG,count=2,pairs=batch).data())
        for row in rows:
            edge=row["id"]
            if not row["texts"] or len(row["texts"])!=len(row["cids"]) or edge in texts:
                raise ValueError("ambiguous evidence scope")
            if not all(cid.startswith(edge[2:]+"#") for cid in row["cids"]):
                raise ValueError("mismatched directed CID")
            texts[edge],refs[edge]=row["texts"],row["cids"]
    if set(wanted)!=texts.keys():
        raise ValueError("missing candidate context")
    return results,expanded,texts,refs,universe


def make_rankings(mini,e5,questions,pool,expanded,texts,refs):
    basic={edge for q in questions for edge in pool[q]["graph"]}
    input_ids=sorted((edge,i) for edge in texts for i in range(len(texts[edge])))
    short_ids=[(edge,i) for edge,i in input_ids if edge in basic]
    short_docs=[common_span(texts[e][i],mini.tokenizer,e5.tokenizer,"passage: ") for e,i in short_ids]
    short_q=[common_span(q,mini.tokenizer,e5.tokenizer,"query: ") for q in questions]
    mini.tokenizer.enable_truncation(max_length=128)
    print(json.dumps({"prompts":len(questions),"common_inputs":len(short_ids),"native_inputs":len(input_ids)}),file=sys.stderr,flush=True)
    t={}
    t0=time.monotonic()
    minvec=mini.encode(short_docs+short_q)
    t["minilm_common_seconds"]=round(time.monotonic()-t0,2)
    t0=time.monotonic()
    e5short=e5.encode(["passage: "+x for x in short_docs]+["query: "+q for q in short_q],128)
    t["e5_common_seconds"]=round(time.monotonic()-t0,2)
    t0=time.monotonic()
    memo={("passage: "+full):vec for full,short,vec in zip((texts[e][i] for e,i in short_ids),short_docs,e5short)
          if full==short}
    memo.update({"query: "+full:vec for full,short,vec in zip(questions,short_q,e5short[len(short_ids):])
                 if full==short})
    whole=["passage: "+texts[e][i] for e,i in input_ids]+["query: "+q for q in questions]
    needed=list(dict.fromkeys(x for x in whole if x not in memo))
    memo.update(zip(needed,e5.encode(needed,512),strict=True))
    e5native=[memo[x] for x in whole]
    t["e5_native_seconds"]=round(time.monotonic()-t0,2)
    t["e5_native_new_inputs"]=len(needed)
    t["e5_truncated_encoded"]=dict(e5.truncated)
    def index_keys(keys,out):
        data=defaultdict(list)
        for (e,i),vec in zip(keys,out):
            data[e].append((i,vec))
        return data
    sets=(("minilm_common",short_ids,minvec),("e5_common",short_ids,e5short),("e5_native",input_ids,e5native))
    result=defaultdict(dict)
    for mode,keys,out in sets:
        data=index_keys(keys,out)
        for q,qvec in zip(questions,out[len(keys):],strict=True):
            ids=expanded[q]["graph"] if mode=="e5_native" else pool[q]["graph"]
            winners={e:max((float(qvec@v),-i) for i,v in data[e]) for e in ids}
            ordinary=sorted(pool[q]["graph"],key=lambda e:(-winners[e][0],e))[:LIMIT]
            result[q][mode]={"pool":pool[q]["graph"],"ranked":ordinary,"selected_pairs":[],
                             "source_ids":{e:refs[e][-winners[e][1]] for e in ordinary}}
            if mode=="e5_native":
                sorted_paths=sorted(pool[q]["pairs"],key=lambda p:(-min(winners[e][0] for e in p[0]),p[0]))
                mids=set()
                pairs=[]
                for pair,mid in sorted_paths:
                    if mid not in mids:
                        mids.add(mid);pairs.append(pair)
                final=mix_bundles(ordinary,pairs,cap=LIMIT)
                result[q]["e5_anchored"]={"pool":expanded[q]["graph"],"ranked":final,
                                          "source_ids":{e:refs[e][-winners[e][1]] for e in final},
                                          "selected_pairs":[pair for pair in pairs if set(pair)<=set(final)]}
    return result,t


def summarize(questions,gold,ranks,universe):
    result=defaultdict(lambda:defaultdict(Counter))
    for row in questions:
        case=row["id"]
        spec=gold[case]
        f=spec.get("kind",case.split("-")[0])
        values=spec.get("gold") or []
        if spec.get("path_metric_excluded") or not values or any(not e.startswith("E:") or "|" in e for e in values):
            continue
        chain=directed_chain(values)
        for name,entry in ranks[case].items():
            t=result[name][f]
            t["questions"]+=1
            t["all10"]+=strict_match(values,entry["ranked"][:10])==len(values)
            t["all45"]+=strict_match(values,entry["ranked"][:45])==len(values)
            t["groups45"]+=strict_match(values,entry["ranked"][:45])
            t["groups_required"]+=len(values)
            t["complete_pool"]+=strict_match(values,entry["pool"])==len(values)
            if f=="H2" and chain:
                t["directed"]+=1
                if not set(chain)<=universe:
                    t["not_in_source_corpus"]+=1
                elif not set(chain)<=set(entry["pool"]):
                    t["outside_candidates"]+=1
                elif not set(chain)<=set(entry["ranked"]):
                    t["outside_k"]+=1
                else:
                    t["both_source_edges_at45"]+=1
                if tuple(chain) in map(tuple,entry["selected_pairs"]):
                    t["explicit_pair_at45"]+=1
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--include-replay-ranks", action="store_true")
    p.add_argument("--connection",type=Path)
    p.add_argument("--mini",type=Path)
    p.add_argument("--e5",type=Path)
    p.add_argument("--challenge-queries",type=Path)
    p.add_argument("--challenge-gold",type=Path)
    p.add_argument("--rankings",type=Path,required=True)
    p.add_argument("--score-only",action="store_true")
    p.add_argument("--challenge-only",action="store_true")
    p.add_argument("--challenge-version",choices=("v1","v2"),default="v1")
    p.add_argument("--locked-query-sha")
    p.add_argument("--locked-gold-sha")
    p.add_argument("--locked-ranking-sha")
    args=p.parse_args()
    if args.challenge_version=="v1":
        q_pin,g_pin,rank_pin=CHALLENGE_SHA,GOLD_SHA,"35fddb413fe1f82ea7c615a7e0d2887f9498721565bf40041172f6b6021b3c86"
    else:
        q_pin,g_pin,rank_pin=args.locked_query_sha,args.locked_gold_sha,args.locked_ranking_sha
        required=(q_pin,g_pin,rank_pin) if args.score_only else (q_pin,)
        if not all(isinstance(pin,str) and re.fullmatch(r"[0-9a-f]{64}",pin) for pin in required):
            raise SystemExit("external reviewer freeze digests required")
    prefix=f"e5_locked_{args.challenge_version}"
    local=args.rankings.resolve()
    if OUT.resolve() not in local.parents:
        raise SystemExit("private working path required")
    if args.challenge_queries and (args.challenge_queries.resolve().parent!=local.parent
                                   or args.challenge_queries.resolve().name!=prefix+"_queries.json"):
        raise SystemExit("expected locked question path")
    challenge=json.loads(args.challenge_queries.read_text()) if args.challenge_queries else []
    if challenge and (not isinstance(challenge,list) or any(
            not isinstance(q,dict) or set(q)!={"id","question"} or not all(isinstance(v,str) and v.strip() for v in q.values())
            for q in challenge) or len({q["id"] for q in challenge})!=len(challenge) or digest(challenge)!=q_pin):
        raise SystemExit("frozen question-only challenge mismatch")
    if (args.challenge_only or args.score_only) and not challenge:
        raise SystemExit("frozen query file required")
    if args.score_only:
        if (not args.challenge_gold or args.challenge_gold.resolve().parent!=local.parent
                or args.challenge_gold.resolve().name!=prefix+"_gold.json"):
            raise SystemExit("expected locked gold path")
        if sha256(local)!=rank_pin:
            raise SystemExit("frozen ranking snapshot hash mismatch")
        snapshot=json.loads(local.read_text())
        actual=json.loads(args.challenge_gold.read_text())
        if digest(actual)!=g_pin:
            raise SystemExit("gold snapshot hash mismatch")
        if digest(challenge)!=snapshot["challenge_sha256"]:
            raise SystemExit("challenge query snapshot mismatch")
        if isinstance(actual,list):
            if len(actual)!=len({q["id"] for q in actual}):
                raise SystemExit("duplicate challenge gold ID")
            actual={q["id"]:q for q in actual}
        if set(actual)!={q["id"] for q in challenge}:
            raise SystemExit("challenge label IDs mismatch")
        universe=set(snapshot["universe"])
        eligible=[]
        counts=Counter()
        for row in challenge:
            spec=actual[row["id"]]
            ids=spec.get("gold") or []
            kind=("H2" if len(ids)==2 and directed_chain(ids) else
                  "H1" if len(ids)==1 and ids[0].startswith("E:") else "unknown")
            counts[f"{kind}_attempted"]+=1
            if kind != "unknown" and set(ids)<=universe:
                eligible.append(row)
                spec["kind"]=kind
                counts[f"{kind}_eligible"]+=1
            else:
                counts["excluded"]+=1
        print(json.dumps({"cohort":counts,"results":summarize(eligible,actual,snapshot["challenge_ranks"],universe)},sort_keys=True))
        return
    from neo4j import GraphDatabase,READ_ACCESS
    db=read_local_connection(args.connection)
    endpoint=("127.0.0.1",int(db["uri"].rsplit(":",1)[1]))
    def guard(event,details):
        if event in ("socket.connect","socket.sendto") and details[1]!=endpoint:
            raise PermissionError("isolated database only")
        if event=="socket.getaddrinfo" and details[0] not in (endpoint[0],b"127.0.0.1"):
            raise PermissionError("isolated database only")
        if event=="open" and isinstance(details[0],(str,bytes)) and Path(os.fsdecode(details[0])).name==".env":
            raise PermissionError("normal .env disabled")
    sys.addaudithook(guard)
    os.environ.update({"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","LANGFUSE_TRACING_ENABLED":"false"})
    mini=CpuMiniLM(args.mini/"model_optimized.onnx",args.mini/"tokenizer.json",
                  "634d0f66c29dc934c8fa72b8a4fe91dd4d420a22f1d82a241058d4316e659a99",
                  "fa685fc160bbdbab64058d4fc91b60e62d207e8dc60b9af5c002c5ab946ded00",4,24)
    e_meta=json.loads((args.e5/"manifest.json").read_text())
    model=args.e5/"model_qint8_arm64.onnx"
    if any(e_meta[f]["repo_commit"]!=REV or e_meta[f]["sha256"]!=sha
           for f,sha in ((model.name,WEIGHT_SHA),("tokenizer.json",E5_TOKENIZER_SHA))):
        raise SystemExit("official E5 metadata does not match pins")
    e5=E5(model,args.e5/"tokenizer.json",E5_TOKENIZER_SHA,WEIGHT_SHA)
    suites={n:[q for f in fs for q in json.loads((ROOT/"data"/f"{f}.json").read_text()) if not q["id"].startswith("B-")]
            for n,fs in (("main",FILES),("check2",("check_v2",)))}
    if args.challenge_only:
        suites={}
    questions=sorted({q["question"] for rows in [*suites.values(),challenge] for q in rows})
    with patch.object(query_log,"write"),patch.object(tracing,"_get_client",return_value=None):
        with GraphDatabase.driver(db["uri"],auth=(db["user"],db["password"]),notifications_min_severity="OFF") as d:
            with d.session(database=db["database"],default_access_mode=READ_ACCESS) as s:
                pool,expanded,texts,refs,universe=prepare(s,questions)
    rank,timing=make_rankings(mini,e5,questions,pool,expanded,texts,refs)
    snapshot={"challenge_sha256":digest(challenge),"challenge_ranks":{q["id"]:rank[q["question"]] for q in challenge},
              "universe":sorted(universe),"timing":timing}
    if args.include_replay_ranks:
        snapshot["replay_ranks"] = {
            name: {q["id"]: rank[q["question"]] for q in rows}
            for name, rows in suites.items()}
    with os.fdopen(os.open(local,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600),"w") as f:
        json.dump(snapshot,f,ensure_ascii=False,sort_keys=True)
    print(json.dumps({"timing":timing,"challenge_ranked":len(challenge),"candidate_edges":len(texts),
                      "replay":{n:summarize(rows,{q["id"]:q for q in rows},{q["id"]:rank[q["question"]] for q in rows},universe)
                                for n,rows in suites.items()}},sort_keys=True))


if __name__=="__main__":
    main()
