"""CPU-only MiniLM candidate reranking against an isolated, read-only Neo4j."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
from unittest.mock import patch

from no_api_retrieval import FILES, ROOT, aggregate, capture, read_local_connection
from lexical_retrieval import build_indexes, rrf

MAX_LENGTH = 128
DIMENSION = 384
CONTEXTS_PER_EDGE = 2

EDGE_TEXTS = """
UNWIND $pairs AS pair
MATCH (a:Paper {pid:pair[0],project:$t})-[:CITES]->(b:Paper {pid:pair[1],project:$t})
MATCH (a)<-[:FROM]-(s:CitationContext {project:$t})-[:ABOUT]->(b)
WHERE s.cid STARTS WITH a.pid+'>'+b.pid+'#' AND trim(coalesce(s.text,'')) <> ''
WITH DISTINCT a,b,s ORDER BY s.cid
RETURN 'E:'+a.pid+'>'+b.pid AS id,
       collect(coalesce(a.title,'')+' '+coalesce(b.title,'')+' '+s.text)[0..$count] AS texts
"""
BODY_TEXTS = """
UNWIND $ids AS id
MATCH (p:Paper {project:$t})-[:HAS_PAGE]->(:Page {project:$t})-[:HAS_CHUNK]->(c:Chunk {chunk_id:id,project:$t})
RETURN DISTINCT 'C:'+c.chunk_id AS id, [coalesce(p.title,'')+' '+c.text] AS texts
"""


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class CpuMiniLM:
    def __init__(self, model, tokenizer, model_sha, tokenizer_sha, threads, batch):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.np,self.batch = np,batch
        if sha256(model) != model_sha or sha256(tokenizer) != tokenizer_sha:
            raise ValueError("확인한 로컬 모델과 토크나이저 SHA256이 맞지 않습니다.")
        ort.disable_telemetry_events()
        settings = ort.SessionOptions()
        settings.intra_op_num_threads = threads
        settings.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model), sess_options=settings, providers=["CPUExecutionProvider"])
        self.input_names = {v.name for v in self.session.get_inputs()}
        if not {"input_ids", "attention_mask"} <= self.input_names <= {"input_ids", "attention_mask", "token_type_ids"}:
            raise ValueError("알 수 없는 입력 계약")
        self.tokenizer = Tokenizer.from_file(str(tokenizer))
        pad_token = "<pad>"
        pad = self.tokenizer.token_to_id(pad_token)
        if pad is None or (self.tokenizer.padding or {}).get("pad_id") != pad:
            raise ValueError("토크나이저 패딩 확인 실패")
        self.tokenizer.enable_truncation(max_length=MAX_LENGTH)
        self.tokenizer.enable_padding(pad_id=pad, pad_token=pad_token)
        outputs = self.session.get_outputs()
        if not outputs:
            raise ValueError("ONNX 출력 없음")
        self.output_name = next((v.name for v in outputs if v.name == "last_hidden_state"), outputs[0].name)
        self.truncated = 0

    def encode(self, texts):
        np = self.np
        out = []
        print(json.dumps({"cpu_embedding_inputs":len(texts)}),file=sys.stderr,flush=True)
        for offset in range(0,len(texts),self.batch):
            if offset and offset % (self.batch*40) == 0:
                print(json.dumps({"cpu_embedding_done":offset}),file=sys.stderr,flush=True)
            batch = self.tokenizer.encode_batch(texts[offset:offset+self.batch])
            self.truncated += sum(bool(x.overflowing) for x in batch)
            inputs = {"input_ids": np.asarray([r.ids for r in batch], dtype=np.int64),
                      "attention_mask": np.asarray([r.attention_mask for r in batch], dtype=np.int64),
                      "token_type_ids": np.asarray([r.type_ids for r in batch], dtype=np.int64)}
            hidden, = self.session.run([self.output_name], {k: inputs[k] for k in self.input_names})
            if len(hidden.shape) != 3 or hidden.shape[-1] != DIMENSION or not np.isfinite(hidden).all():
                raise ValueError("예상한 384차원 토큰 출력이 아닙니다.")
            mask = inputs["attention_mask"][...,None]
            avg = (hidden*mask).sum(axis=1) / np.maximum(mask.sum(axis=1),1)
            norms = np.linalg.norm(avg,axis=1,keepdims=True)
            if not np.isfinite(avg).all() or (norms <= 0).any():
                raise ValueError("유효하지 않은 임베딩")
            out.extend((avg/norms).astype(np.float32))
        return out


def candidates(session, questions, project):
    graph_index,body_index = build_indexes(session,project)
    edge_ids = frozenset(graph_index.identities)
    result = {}
    for question in questions:
        seed = capture(session,question,graph_filter=edge_ids)
        result[question] = {"graph": rrf(seed["graph"],graph_index.rank(question,45),90),
                            "word": rrf(seed["word"],body_index.rank(question,45),90),
                            "has_anchor": seed["has_anchor"],"has_english_query": seed["has_english_query"]}
    return result


def source_texts(session, pools, project):
    wanted = set().union(*(set(p["graph"]+p["word"]) for p in pools.values()))
    pairs = [identity[2:].split(">",1) for identity in sorted(wanted) if identity.startswith("E:")]
    ids = [identity[2:] for identity in sorted(wanted) if identity.startswith("C:")]
    dictionary = {}
    for query, items, param in ((EDGE_TEXTS,pairs,"pairs"),(BODY_TEXTS,ids,"ids")):
        for i in range(0,len(items),250):
            batch = items[i:i+250]
            rows = session.execute_read(lambda tx: tx.run(query,t=project,count=CONTEXTS_PER_EDGE,
                                                         **{param: batch}).data())
            for row in rows:
                snippets = row["texts"]
                if (row["id"] in dictionary or not isinstance(snippets,list) or not snippets
                        or not all(isinstance(s,str) and s.strip() for s in snippets)):
                    raise ValueError("모호하거나 비어 있는 근거 입력")
                dictionary[row["id"]] = snippets
    if dictionary.keys() != wanted:
        raise ValueError("비교 후보에 검증 가능한 원문이 빠져 있어 중단했습니다.")
    return dictionary


def evaluate(cases, pools, sources, encode):
    """Gold does not participate in selecting, encoding, or reranking candidates."""
    representations = [(identity,text) for identity in sorted(sources) for text in sources[identity]]
    questions = sorted(pools)
    started = time.monotonic()
    encoded = encode([text for _,text in representations] + questions)
    print(json.dumps({"embedded_input_count":len(encoded),"embedding_seconds":round(time.monotonic()-started,2)}),
          file=sys.stderr,flush=True)
    if len(encoded) != len(representations) + len(questions):
        raise ValueError("임베딩 자료 수 불일치")
    vectors = {}
    for (identity,_),vector in zip(representations,encoded):
        vectors.setdefault(identity,[]).append(vector)
    queries = dict(zip(questions,encoded[len(representations):]))
    ranks = {}
    for question in questions:
        pool = pools[question]
        q = queries[question]
        def score(identity):
            return max(float(q @ vector) for vector in vectors[identity])
        reference = {**pool,**{k: pool[k][:45] for k in ("graph","word")}}
        semantic = {**pool,**{k: sorted(pool[k],key=lambda identity:(-score(identity),identity))[:45]
                              for k in ("graph","word")}}
        ranks[question] = reference,semantic

    def scope(case):
        tag = "C:" if case["id"].startswith("B-") else "E:"
        outside = any(not all(part.startswith(tag) for part in group.split("|")) for group in case.get("gold") or [])
        return {**case,"gold_outside_family":outside}

    scoped = list(map(scope,cases))
    return {label:aggregate(scoped,lambda question:ranks[question][i])
            for i,label in enumerate(("same_pool_rrf","minilm_rerank"))}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connection",type=Path,required=True)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--tokenizer",type=Path,required=True)
    parser.add_argument("--model-sha256",required=True)
    parser.add_argument("--tokenizer-sha256",required=True)
    parser.add_argument("--suite",choices=("main","check2","both"),default="both")
    parser.add_argument("--threads",type=int,default=2,choices=range(1,5))
    parser.add_argument("--batch",type=int,default=24,choices=(8,16,24,32))
    args=parser.parse_args(argv)
    from lineage import config,query_log,tracing
    from neo4j import GraphDatabase,READ_ACCESS
    try:
        d=read_local_connection(args.connection)
        endpoint=("127.0.0.1",int(d["uri"].rsplit(":",1)[1]))
        def guard(event,details):
            if event in ("socket.connect","socket.sendto") and details[1]!=endpoint:
                raise PermissionError("격리 루프백 외 연결 금지")
            if event=="socket.getaddrinfo" and details[0] not in ("127.0.0.1",b"127.0.0.1"):
                raise PermissionError("격리 루프백 외 조회 금지")
            if event=="open" and isinstance(details[0],(str,bytes)) and Path(os.fsdecode(details[0])).name==".env":
                raise PermissionError(".env 접근 금지")
        sys.addaudithook(guard)
        os.environ.update({"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","LANGFUSE_TRACING_ENABLED":"false"})
        encoder=CpuMiniLM(args.model,args.tokenizer,args.model_sha256,args.tokenizer_sha256,args.threads,args.batch)
        names = (("main",FILES),("check2",("check_v2",)))
        suites={name:[row for f in files for row in json.loads((ROOT/"data"/f"{f}.json").read_text())]
                for name,files in names if args.suite in ("both",name)}
        if any(len(rows)!=len({q["id"] for q in rows}) for rows in suites.values()):
            raise ValueError("중복 문항 ID")
        questions=sorted({q["question"] for rows in suites.values() for q in rows})
        with patch.object(query_log,"write"),patch.object(tracing,"_get_client",return_value=None):
            with GraphDatabase.driver(d["uri"],auth=(d["user"],d["password"]),
                                      notifications_min_severity="OFF") as driver:
                with driver.session(database=d["database"],default_access_mode=READ_ACCESS) as session:
                    pools=candidates(session,questions,config.PROJECT_TAG)
                    sources=source_texts(session,pools,config.PROJECT_TAG)
        print(json.dumps({"prepared_candidate_ids":len(sources),"questions":len(questions)}),file=sys.stderr,flush=True)
        # Compute identical numeric embeddings once for exact same evidence/questions across both suites.
        memo={}
        def encode(values):
            unknown=list(dict.fromkeys(t for t in values if t not in memo))
            memo.update(zip(unknown,encoder.encode(unknown),strict=True))
            return [memo[t] for t in values]
        result={}
        for name,rows in suites.items():
            subset={q["question"]:pools[q["question"]] for q in rows}
            ids={p for x in subset.values() for k in ("graph","word") for p in x[k]}
            result[name]=evaluate(rows,subset,{p:sources[p] for p in ids},encode)
        print(json.dumps({"results":result,"unique_corpus_inputs":sum(map(len,sources.values())),
                          "candidate_ids":len(sources),"unique_questions":len(questions),
                          "truncated_unique_texts":encoder.truncated,"max_tokens":MAX_LENGTH},sort_keys=True))
        return 0
    except Exception as error:
        frame = traceback.extract_tb(error.__traceback__)[-1]
        print(f"격리 로컬 의미 검색 중단: {type(error).__name__} ({Path(frame.filename).name}:{frame.lineno})",file=sys.stderr)
        return 2


if __name__=="__main__":
    sys.exit(main())
