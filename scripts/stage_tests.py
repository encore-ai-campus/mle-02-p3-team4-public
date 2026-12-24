"""검증·계획 단계만 따로 재는 무료 시험. 로컬 DB를 읽기만 하고 모델을 부르지 않는다.

검증: 맞는 답과 일부러 틀리게 만든 답을 verification_node 에 넣는다. 의미 검증(LLM)은 '모두 통과'로 고정하므로
      결과는 코드 검사만의 성적이다. 문장 틀은 Gemini 가 검사 코드를 보지 않고 쓴 것이다(2026-12-24).
계획: 저장된 실행 기록에서 계획 단계가 정답의 중간 논문을 골랐는지 센다.
"""
import collections
import glob
import json
import os
import sys

sys.path[:0] = ["src"]
os.environ.update(LINEAGE_NO_DOTENV="1", OPENAI_API_KEY="", LINEAGE_CONFLICT_CHECK="off")
LOCAL = os.environ.get("STAGE_DB_JSON", "")        # 접속 정보 파일(uri·user·password·database). 없으면 NEO4J_* 환경 변수
conn = (json.load(open(LOCAL)) if os.path.exists(LOCAL) else
        {"uri": os.environ.get("NEO4J_URI"), "user": os.environ.get("NEO4J_USER"),
         "password": os.environ.get("NEO4J_PASSWORD"), "database": os.environ.get("NEO4J_DATABASE", "neo4j")})

from neo4j import GraphDatabase

from lineage import config, graph as db, planner, search, verify

PHRASINGS = [
    "{A} 논문은 {B} 논문을 인용하고 있습니다.",
    "{B} 논문은 {A} 논문에 의해 인용되었습니다.",
    "{B} 논문은 {A} 논문이 인용한 선행 연구입니다.",
    "{A} 논문은 {B} 논문을 인용한 후속 연구입니다.",
    "인용 관계는 {A} 논문 → {B} 논문 방향으로 확인됩니다.",
    "{A} 논문의 참고문헌 목록에 {B} 논문이 포함되어 있습니다.",
    "{B} 논문의 피인용 목록에서 {A} 논문을 확인할 수 있습니다.",
    "{A} 논문 본문에서 {B} 논문이 인용된 기록이 확인됩니다.",
    "{A} 논문은 관련 연구를 정리하면서 {B} 논문을 참조하고 있습니다.",
    "{A} 논문은 {B} 논문의 내용을 끌어와 자신의 주장을 뒷받침합니다.",
    "확인된 인용 정보에 따르면 {A} 논문이 {B} 논문을 출처로 제시했습니다.",
    "인용 주체는 {A} 논문이며, 인용 대상은 {B} 논문입니다.",
]
SHORT = {pid: name for name, pid in reversed(list(search.ALIASES.items()))}


def edge_item(r: dict) -> dict:
    return {"id": f"E:{r['citing_id']}>{r['cited_id']}", "kind": "citation_edge", "source": "graph",
            "citing": r["citing"], "cited": r["cited"], "labels": r["labels"], "label_source": r["label_source"],
            "text": " / ".join(r["texts"]), "sentences": r["sentences"]}


def run_verifier(claim: str, ids: list, evidence: list) -> bool:
    """답으로 통과하면 True."""
    state = {"question": "시험", "evidence": evidence, "attempts": config.MAX_REASON_ATTEMPTS, "trace": [],
             "draft": {"answerable": True, "answer": claim, "claims": [{"text": claim, "evidence_ids": ids}]}}
    return verify.verification_node(state).get("status") == "answered"


def verifier_test(session, questions: list) -> dict:
    cache = {}

    def edges_from(pid):
        if pid not in cache:
            cache[pid] = {r["cited_id"]: edge_item(r) for r in
                          db.fetch(session, "stage_test", db.EDGES_FROM, ids=[pid], strong=None)}
        return cache[pid]

    verify.judge = lambda *a: {"results": [{"i": 0, "verdict": "supported", "reason": ""}],
                               "answers_question": True, "question_reason": ""}
    pairs = sorted({tuple(e.split(">")) for q in questions for path in q["paths"] for e in path})
    pairs = [(a, b) for a, b in pairs if b in edges_from(a) and a not in edges_from(b)]
    titles = {}
    for a, b in pairs:
        item = edges_from(a)[b]
        titles[a], titles[b] = item["citing"], item["cited"]

    def name(pid):
        return SHORT.get(pid) or titles[pid]

    def citing_others(b, not_a):
        for c in sorted(titles):
            if c not in (not_a, b) and b in edges_from(c) and edges_from(c)[b]["sentences"]:
                return c
        return None

    rows = []                                                   # (종류, 통과해야 하는가, 통과했는가)
    for a, b in pairs:
        item = edges_from(a)[b]
        good = f"{name(a)} 논문은 {name(b)} 논문을 인용합니다."
        for i, form in enumerate(PHRASINGS):
            right = form.format(A=name(a), B=name(b))
            flipped = form.format(A=name(b), B=name(a))
            rows.append((f"맞는 인용 문장|{i}", True, run_verifier(right, [item["id"]], [item])))
            rows.append((f"방향 뒤집기|{i}", False, run_verifier(flipped, [item["id"]], [item])))
        rows.append(("없는 근거 번호", False, run_verifier(good, ["E:0000.00000>0000.00001"], [item])))
        rows.append(("근거 없는 주장", False, run_verifier(good, [], [item])))
        unrelated = [c for c in sorted(titles) if c not in (a, b) and c not in edges_from(a)]
        for label, known in (("없는 인용(별칭 있는 논문)", True), ("없는 인용(제목만 있는 논문)", False)):
            other = next((c for c in unrelated if (c in SHORT) == known), None)
            if other:
                rows.append((label, False,
                             run_verifier(f"{name(a)} 논문은 {name(other)} 논문을 인용합니다.", [item["id"]], [item])))
        third = citing_others(b, a)
        if third:
            claim = f"{name(a)} 논문은 {name(b)} 논문의 방식을 설명합니다."
            theirs = edges_from(third)[b]
            rows.append(("다른 논문의 문장을 근거로", False, run_verifier(claim, [theirs["id"]], [theirs])))
            rows.append(("맞는 근거(대조)", True, run_verifier(claim, [item["id"]], [item])))
        rows.append(("지어낸 수치", False,
                     run_verifier(f"{name(a)} 논문은 {name(b)} 논문보다 정확도가 37% 높다고 보고합니다.", [item["id"]], [item])))
        rows.append(("지어낸 내용", False,
                     run_verifier(f"{name(a)} 논문은 {name(b)} 논문이 의료 데이터에서 실패한다고 지적합니다.", [item["id"]], [item])))

    paths = sorted({tuple(p) for q in questions for p in q["paths"] if len(p) == 2})
    for first, second in paths:
        (a, m), (m2, z) = first.split(">"), second.split(">")
        if m != m2 or m not in edges_from(a) or z not in edges_from(m):
            continue
        items = [dict(edges_from(a)[m]), dict(edges_from(m)[z])]
        titles.update({a: items[0]["citing"], m: items[0]["cited"], z: items[1]["cited"]})
        for half, e in enumerate(items, 1):
            e["chain"] = [(1, a, m, z, titles[a], titles[m], titles[z], half)]
        ids = [e["id"] for e in items]
        wrong = next(c for c in sorted(titles) if c not in (a, m, z) and c not in edges_from(a))
        for label, mid, expected, cited in (("맞는 중간 논문(대조)", m, True, ids), ("틀린 중간 논문", wrong, False, ids),
                                            ("경로의 인용 하나 빠짐", m, False, ids[:1])):
            text = f"{name(a)} 논문에서 {name(z)} 논문으로 이어지는 중간 논문은 {name(mid)} 논문입니다."
            rows.append((label, expected, run_verifier(text, cited, items)))

    out, by_phrasing = collections.OrderedDict(), collections.defaultdict(dict)
    for label, expected, passed in rows:
        kind, _, form = label.partition("|")
        total = out.setdefault(kind, {"통과해야 함": expected, "시험": 0, "맞게 처리": 0})
        total["시험"] += 1
        total["맞게 처리"] += passed == expected
        if form:
            cell = by_phrasing[int(form)].setdefault(kind, [0, 0])
            cell[0] += passed == expected
            cell[1] += 1
    return {"인용 쌍": len(pairs), "종류별": out,
            "문장 틀별": [{"틀": PHRASINGS[i], **{k: f"{v[0]}/{v[1]}" for k, v in by_phrasing[i].items()}}
                        for i in sorted(by_phrasing)]}


def planner_test(session, questions: list) -> dict:
    """정답이 두 인용인 문항: 두 인용이 공유하는 중간 논문을 (1) 후보에 올렸나 (2) 계획이 골랐나."""
    rows = []
    for q in questions:
        saved = f"data_private/eval30_final2/{q['id']}.json"
        if not q["paths"] or len(q["paths"][0]) != 2 or not os.path.exists(saved):
            continue
        record = json.load(open(saved))
        trace = record.get("trace") or []
        chosen_line = next((t for t in trace if t.startswith("planner:")), "planner: 실행 안 됨")
        papers, authors = search.link_entities(session, q["question"])
        mids = set()
        for first, second in q["paths"]:
            shared = set(first.split(">")) & set(second.split(">"))
            mids |= shared
        new_mids = mids - set(papers)
        candidates = {c["id"] for c in planner.bridge_candidates(session, papers, authors)}
        mid_titles = [r["title"] for r in session.run(
            "MATCH (p:Paper {project:$project}) WHERE p.pid IN $ids RETURN p.title AS title",
            project=config.PROJECT_TAG, ids=list(new_mids))]
        rows.append({"id": q["id"], "중간 논문이 질문에 있음": not new_mids,
                     "후보에 있음": bool(new_mids & candidates) if new_mids else None,
                     "계획이 고름": any(t[:40] in chosen_line for t in mid_titles) if new_mids else None,
                     "경로 조회가 대신함": "생략" in chosen_line,
                     "정답 인용이 추론까지": record.get("gold_in_evidence"), "상태": record.get("status"),
                     "계획 기록": chosen_line})
    need = [r for r in rows if not r["중간 논문이 질문에 있음"] and not r["경로 조회가 대신함"]]
    return {"2-hop 문항": len(rows), "중간 논문을 찾아야 하는 문항": len(need),
            "후보에 있음": sum(r["후보에 있음"] for r in need), "계획이 고름": sum(r["계획이 고름"] for r in need),
            "문항": rows}


def main() -> None:
    if os.path.exists("data/representative30_v1.json"):
        questions = json.load(open("data/representative30_v1.json"))
    else:                                       # 공개 저장소에는 정답 인용 쌍만 있다. 계획 시험은 실행 기록이 없어 빠진다
        questions = [{"id": k, "paths": v} for k, v in json.load(open("eval/gold_paths-20261224.json")).items()]
    with GraphDatabase.driver(conn["uri"], auth=(conn["user"], conn["password"])) as driver:
        with driver.session(database=conn["database"], default_access_mode="READ") as session:
            result = {"date": "2026-12-24", "model_calls": 0,
                      "verifier_code_checks": verifier_test(session, questions),
                      "planner": planner_test(session, questions)}
    os.makedirs("data_private/eval", exist_ok=True)
    path = "data_private/eval/stage_tests_20261224.json"
    with open(path, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
