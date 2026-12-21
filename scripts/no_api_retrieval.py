"""고정 공개 질문의 로컬 검색 기준선. LLM·벡터·설정 파일 없이 집계만 출력."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import sys
import traceback
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lineage.local_path_demo import read_local_connection  # noqa: E402

FILES = ("hybrid_eval_v1", "hybrid_eval_v2_2hop_extra", "eval_3hop_v1",
         "body_eval_v1", "insufficient_v1", "out_of_scope_v0")
RANKS = (5, 10, 45)
BODY_QUERY = """
CALL db.index.fulltext.queryNodes('chunk_text', $terms, {limit: $pool}) YIELD node, score
WHERE node.project=$project
MATCH (:Paper {pid:node.pid, project:$project})-[:HAS_PAGE]->(:Page {project:$project})-[:HAS_CHUNK]->(node)
RETURN node.chunk_id AS id, max(score) AS score ORDER BY score DESC, id ASC LIMIT $k
"""


def capture(session, question, strategy="baseline", cache=None, graph_filter=None, bridge=None):
    """검색은 질문 문자열과 읽기 세션만 받아서 정답 정보에 접근할 수 없다."""
    from lineage import config, search

    anchors, authors = search.link_entities(session, question)
    candidates = search.graph_evidence(session, anchors, authors, [], []) if anchors or authors else []
    ordered = search.structural_rank(sorted(candidates, key=lambda row: row["id"]), anchors)
    graph_ids = list(dict.fromkeys([*(row["id"] for row in ordered), *(f"P:{pid}" for pid in anchors)]))
    paths = []
    if strategy == "paths":
        from lineage.citation_paths import mix_path_ids
        paths = search.citation_path_search(session, question, linked=anchors, cache=cache)
        graph_ids = mix_path_ids(graph_ids, paths, cap=max(RANKS))
    elif strategy == "joint-paths":
        from lineage.joint_paths import promote
        graph_ids, paths = promote(session, question, anchors, search.ALIASES, graph_ids, cache,
                                   max(RANKS), return_paths=True)
    elif strategy == "context-bridge":
        graph_ids, paths = bridge.promote(question, anchors, search.ALIASES, graph_ids, max(RANKS))
    if graph_filter is not None:
        graph_ids = [edge for edge in graph_ids if edge in graph_filter]
    words = search.word_query(question)
    body_ids = []
    if words:
        def fetch(tx):
            return [f"C:{row['id']}" for row in tx.run(
                BODY_QUERY, terms=words, pool=config.BODY_POOL, project=config.PROJECT_TAG, k=max(RANKS))]
        body_ids = session.execute_read(fetch)
    return {"graph": graph_ids[:max(RANKS)], "word": body_ids,
            "has_anchor": bool(anchors or authors), "has_english_query": bool(words), "paths": paths}


def score(ranked, gold):
    """OR 대안(C:...)은 하나의 요건, 다른 골드 요건은 모두 독립적으로 계산한다."""
    from retrieval_metrics import matches

    return {k: sum(any(matches(candidate, requirement) for candidate in ranked[:k]) for requirement in gold)
            for k in RANKS}


def aggregate(cases, retrieve):
    totals = defaultdict(lambda: {
        "n": 0, "graph_candidates": 0, "word_candidates": 0, "no_anchor": 0, "no_english_query": 0,
        "gold_scored": 0, "gold_groups": 0, "gold_path_excluded": 0, "gold_missing": 0,
        "gold_outside_family": 0,
        "directed_chain_eligible": 0, "directed_chain_with_context": 0,
        "groups_hit": dict.fromkeys(RANKS, 0), "any_hit": dict.fromkeys(RANKS, 0),
        "all_hit": dict.fromkeys(RANKS, 0),
    })
    for case in cases:
        result = retrieve(case["question"])
        family = case["id"].partition("-")[0]
        acc = totals[family]
        acc["n"] += 1
        acc["no_anchor"] += not result["has_anchor"]
        acc["no_english_query"] += not result["has_english_query"]
        for key in ("graph", "word"):
            acc[key + "_candidates"] += bool(result[key])
        gold = case.get("gold") or []
        if case.get("path_metric_excluded"):
            acc["gold_path_excluded"] += 1
        elif case.get("gold_outside_family"):
            acc["gold_outside_family"] += 1
        elif not gold:
            acc["gold_missing"] += 1
        else:
            acc["gold_scored"] += 1
            acc["gold_groups"] += len(gold)
            if len(gold) >= 2 and all(g.startswith("E:") for g in gold):
                acc["directed_chain_eligible"] += 1
                needed = set(gold)
                ranked = set(result["graph"])
                acc["directed_chain_with_context"] += any(
                    needed <= {h["id"] for h in path["hops"]} <= ranked
                    and all(h["context_status"] == "linked" for h in path["hops"])
                    and len({h["traversed_with_citation"] for h in path["hops"]}) == 1
                    for path in result.get("paths", [])
                )
            for k, hits in score(result["word" if family == "B" else "graph"], gold).items():
                acc["groups_hit"][k] += hits
                acc["any_hit"][k] += bool(hits)
                acc["all_hit"][k] += hits == len(gold)
    return dict(totals)


def explain(paths):
    """공개 원문 주소와 출처 연결 상태만 내보낸다. 저장된 원문 문장은 내보내지 않는다."""
    def arxiv(pid):
        return f"https://arxiv.org/abs/{pid}" if re.fullmatch(r"\d{4}\.\d{4,5}", pid) else None

    return [{"paper_ids": path["paper_ids"],
             "hops": [{"citing": hop["citing"], "cited": hop["cited"],
                       "source_url": arxiv(hop["citing"]), "target_url": arxiv(hop["cited"]),
                       "linked_context_count": len(hop["sentences"]), "context_status": hop["context_status"],
                       "traversed_with_citation": hop["traversed_with_citation"]}
                      for hop in path["hops"]]}
            for path in paths[:5]]


def lexical_comparison(session, cases):
    """Compare E-to-E and C-to-C at identical k and strictly post-retrieval gold."""
    from lineage.config import PROJECT_TAG
    from lexical_retrieval import build_indexes, rrf

    graph_index, body_index = build_indexes(session, PROJECT_TAG)
    candidates = {}
    edge_universe = frozenset(graph_index.identities)
    for case in cases:
        question = case["question"]
        if question in candidates:
            continue
        original = capture(session, question, graph_filter=edge_universe)
        scoped = original
        lexical = {**original, "graph": graph_index.rank(question, max(RANKS)),
                   "word": body_index.rank(question, max(RANKS))}
        fused = {**original, **{key: rrf(scoped[key], lexical[key], max(RANKS)) for key in ("graph", "word")}}
        candidates[question] = {"graph_or_word": scoped, "tfidf_cosine": lexical, "rrf": fused}
    # Selection criteria only affect scoring. Each retrieval has already completed.
    comparable = []
    for case in cases:
        prefix = "C:" if case["id"].startswith("B-") else "E:"
        gold = case.get("gold") or []
        invalid = any(not all(part.startswith(prefix) for part in group.split("|")) for group in gold)
        comparable.append({**case, "gold_outside_family": invalid})
    return {"corpus": {"citation_documents": len(graph_index.identities),
                       "directed_edges": len(set(graph_index.identities)),
                       "body_chunks": len(set(body_index.identities))},
            "comparison": {method: aggregate(comparable, lambda q: candidates[q][method])
                           for method in ("graph_or_word", "tfidf_cosine", "rrf")}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connection", required=True, type=Path)
    parser.add_argument("--strategy", choices=("baseline", "paths", "joint-paths", "context-bridge", "lexical-compare"), default="baseline")
    parser.add_argument("--suite", choices=("main", "check2"), default="main")
    parser.add_argument("--question", help="한 질문의 경로 후보 5개를 원문 없이 표시")
    args = parser.parse_args(argv)
    from neo4j import GraphDatabase, READ_ACCESS
    from lineage import query_log

    try:
        data = read_local_connection(args.connection)
        endpoint = ("127.0.0.1", int(data["uri"].rsplit(":", 1)[1]))
        def guard(event, details):
            if event in ("socket.connect", "socket.sendto") and details[1] != endpoint:
                raise PermissionError("설정된 로컬 DB 외에는 연결하지 않습니다.")
            if event == "open" and isinstance(details[0], (str, bytes)) and Path(os.fsdecode(details[0])).name == ".env":
                raise PermissionError(".env를 읽지 않습니다.")
        sys.addaudithook(guard)
        names = FILES if args.suite == "main" else ("check_v2",)
        cases = [row for name in names for row in json.loads((ROOT / "data" / f"{name}.json").read_text())]
        if len({q["id"] for q in cases}) != len(cases):
            raise ValueError("평가 질문 ID가 중복됩니다.")
        with patch.dict(os.environ, {"LANGFUSE_TRACING_ENABLED": "false"}), patch.object(query_log, "write"):
            with GraphDatabase.driver(data["uri"], auth=(data["user"], data["password"]),
                                      connection_timeout=5, max_transaction_retry_time=0,
                                      notifications_min_severity="OFF") as driver:
                with driver.session(database=data["database"], default_access_mode=READ_ACCESS) as session:
                    if args.question:
                        result = {"candidate_paths": explain(capture(session, args.question, "paths")["paths"]),
                                  "note": "원문 연결 후보이며 답변 또는 의미 검증이 아닙니다."}
                    elif args.strategy == "lexical-compare":
                        result = lexical_comparison(session, cases)
                    else:
                        cache = {}
                        bridge = None
                        if args.strategy == "context-bridge":
                            from lineage.config import PROJECT_TAG
                            from lineage.context_bridge import load_context_bridge
                            from lexical_retrieval import SparseCosine
                            bridge = load_context_bridge(session, PROJECT_TAG, SparseCosine)
                        result = aggregate(cases, lambda q: capture(session, q, args.strategy, cache=cache, bridge=bridge))
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    except Exception as error:
        frames = traceback.extract_tb(error.__traceback__)
        print(f"로컬 검색 검증 중단: {type(error).__name__} ({Path(frames[-1].filename).name}:{frames[-1].lineno})", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
