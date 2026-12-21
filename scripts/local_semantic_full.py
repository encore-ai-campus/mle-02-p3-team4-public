"""Exact local citation cosine; truncate vs all tokenizer windows, no persistent vectors."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from local_semantic_rerank import CpuMiniLM, MAX_LENGTH
from no_api_retrieval import FILES, ROOT, read_local_connection, aggregate
from h2_stage_diagnostic import directed_chain

SOURCE = """
MATCH (a:Paper {project:$t})<-[:FROM]-(x:CitationContext {project:$t})-[:ABOUT]->(b:Paper {project:$t})
MATCH (a)-[:CITES]->(b)
WHERE x.cid STARTS WITH a.pid+'>'+b.pid+'#' AND trim(coalesce(x.text,'')) <> ''
WITH DISTINCT a,b,x ORDER BY x.cid,a.pid,b.pid
RETURN 'E:'+a.pid+'>'+b.pid AS id,x.cid AS cid,
       coalesce(a.title,'')+' '+coalesce(b.title,'')+' '+x.text AS text
"""
STRIDE = 32
MODEL_REVISION = "faf4aa4225822f3bc6376869cb1164e8e3feedd0"
TOKENIZER_SHA256 = "fa685fc160bbdbab64058d4fc91b60e62d207e8dc60b9af5c002c5ab946ded00"


def best_per_edge(scores, records, cap, allowed=None):
    """Eligibility and max-pooling precede the evidence budget."""
    winners={}
    for score, (edge,cid,start,end) in zip(scores,records,strict=True):
        if allowed is not None and edge not in allowed:
            continue
        rank=(-float(score),cid,start,end)
        if edge not in winners or rank<winners[edge]:
            winners[edge]=rank
    return sorted(winners,key=lambda e:(winners[e][0],e))[:cap],winners


def infer(encoder, encodings):
    np=encoder.np
    inputs={key:np.asarray([getattr(x,attr) for x in encodings],dtype=np.int64)
            for key,attr in (("input_ids","ids"),("attention_mask","attention_mask"),("token_type_ids","type_ids"))}
    hidden,=encoder.session.run([encoder.output_name],{k:inputs[k] for k in encoder.input_names})
    mask=inputs["attention_mask"][...,None]
    if (len(hidden.shape)!=3 or hidden.shape[-1]!=384
            or hidden.shape[:2]!=inputs["attention_mask"].shape or not np.isfinite(hidden).all()):
        raise ValueError("wrong model output")
    mean=(hidden*mask).sum(axis=1)/np.maximum(mask.sum(axis=1),1)
    norm=np.linalg.norm(mean,axis=1,keepdims=True)
    if not np.isfinite(mean).all() or (norm<=0).any():
        raise ValueError("invalid pooled vector")
    return (mean/norm).astype(np.float32)


def windows(encoding):
    return [encoding,*encoding.overflowing]


def embed_corpus(encoder, docs):
    np=encoder.np
    encoder.tokenizer.enable_truncation(max_length=MAX_LENGTH,stride=STRIDE)
    pad=encoder.tokenizer.padding
    encoder.tokenizer.no_padding()
    meta, first, blocks, pending = [],[],[],[]
    # Pretokenize individual windows; padding is done per actual ONNX batch.
    def flush():
        # Encoding.pad mutates the window. Offsets were captured before this step.
        size=max(len(x.ids) for x in pending)
        for x in pending:
            x.pad(size,pad_id=pad["pad_id"],pad_token=pad["pad_token"])
        blocks.append(infer(encoder,pending))
        pending.clear()
    now=time.monotonic()
    for n,doc in enumerate(docs,1):
        pieces=windows(encoder.tokenizer.encode(doc["text"]))
        first.append(len(meta))
        for x in pieces:
            offsets=[(a,b) for (a,b),special in zip(x.offsets,x.special_tokens_mask) if not special and b>a]
            if not offsets:
                raise ValueError("missing source window offsets")
            meta.append((doc["id"],doc["cid"],offsets[0][0],offsets[-1][1]))
            pending.append(x)
            if len(pending)==encoder.batch:
                flush()
        if n%2000==0:
            print(json.dumps({"contexts_done":n,"windows":len(meta),"seconds":round(time.monotonic()-now,1)}),file=sys.stderr,flush=True)
    if pending:
        flush()
    encoder.tokenizer.enable_padding(pad_id=pad["pad_id"],pad_token=pad["pad_token"])
    encoder.tokenizer.enable_truncation(max_length=MAX_LENGTH)
    return np.concatenate(blocks,axis=0),meta,first


def score_cases(cases, ranked):
    selected=[]
    for q in cases:
        if q["id"].startswith("B-"):
            continue
        wrong=any(not g.startswith("E:") or "|" in g for g in q.get("gold",()))
        selected.append({**q,"gold_outside_family":wrong})
    return aggregate(selected,lambda q:{"graph":ranked[q],"word":[],"has_anchor":False,"has_english_query":False})


def scoped_chain(cases, ranked, universe):
    eligible=recovered=0
    for q in cases:
        chain=directed_chain(q.get("gold",[]))
        if not chain or q.get("path_metric_excluded") or not set(chain)<=universe:
            continue
        eligible+=1
        recovered+=set(chain)<=set(ranked[q["question"]])
    return {"eligible":eligible,"complete_at45":recovered}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--connection",type=Path,required=True)
    p.add_argument("--model-dir",type=Path,required=True)
    args=p.parse_args()
    from neo4j import GraphDatabase,READ_ACCESS
    d=read_local_connection(args.connection)
    endpoint=("127.0.0.1",int(d["uri"].rsplit(":",1)[1]))
    def protect(event,a):
        if event in ("socket.connect","socket.sendto") and a[1]!=endpoint:
            raise PermissionError("outside pinned local graph")
        if event=="socket.getaddrinfo" and a[0] not in ("127.0.0.1",b"127.0.0.1"):
            raise PermissionError("outside pinned local graph")
        if event=="open" and isinstance(a[0],(str,bytes)) and Path(os.fsdecode(a[0])).name==".env":
            raise PermissionError("default config prohibited")
    sys.addaudithook(protect)
    os.environ.update({"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","LANGFUSE_TRACING_ENABLED":"false"})
    m=args.model_dir
    manifest=json.loads((m/"manifest.json").read_text())
    tok=manifest["tokenizer.json"]
    model_sha="634d0f66c29dc934c8fa72b8a4fe91dd4d420a22f1d82a241058d4316e659a99"
    if tok["repo_commit"]!=MODEL_REVISION or tok["sha256"]!=TOKENIZER_SHA256:
        raise ValueError("unexpected pinned tokenizer metadata")
    encoder=CpuMiniLM(m/"model_optimized.onnx",m/"tokenizer.json",model_sha,TOKENIZER_SHA256,4,32)
    with GraphDatabase.driver(d["uri"],auth=(d["user"],d["password"]),notifications_min_severity="OFF") as driver:
        with driver.session(database=d["database"],default_access_mode=READ_ACCESS) as s:
            docs=s.execute_read(lambda tx:tx.run(SOURCE,t="paper_lineage").data())
    keys={(r["id"],r["cid"]) for r in docs}
    if len(docs)!=23168 or len(keys)!=len(docs):
        raise ValueError("unexpected frozen local corpus")
    print(json.dumps({"planned_contexts":len(docs),"edges":len({r["id"] for r in docs})}),file=sys.stderr,flush=True)
    then=time.monotonic()
    matrix,meta,first=embed_corpus(encoder,docs)
    suites={suite:[row for f in files for row in json.loads((ROOT/"data"/f"{f}.json").read_text())]
            for suite,files in (("main",FILES),("check2",("check_v2",)))}
    questions=sorted({q["question"] for cases in suites.values() for q in cases})
    q_vectors=encoder.encode(questions)
    ranks=[{},{}]
    truncated=[meta[i] for i in first]
    for q,q_vec in zip(questions,q_vectors,strict=True):
        scores=matrix@q_vec
        ranks[0][q]=best_per_edge(scores[first],truncated,45)[0]
        ranks[1][q]=best_per_edge(scores,meta,45)[0]
    universe={x[0] for x in meta}
    print(json.dumps({"contexts":len(docs),"windows":len(meta),"edges":len(universe),
                      "embedding_and_scoring_seconds":round(time.monotonic()-then,2),
                      "suites":{s:{a:{"coverage":score_cases(cases,r),
                                      "strict_directed":scoped_chain([q for q in cases if q["id"].startswith("H2-")],r,universe)}
                                    for a,r in zip(("truncated","split"),ranks,strict=True)} for s,cases in suites.items()}},sort_keys=True))


if __name__=="__main__":
    main()
