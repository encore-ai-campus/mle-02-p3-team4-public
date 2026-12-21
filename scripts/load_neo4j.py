"""논문 계보 그래프를 Neo4j에 적재한다 (멱등, 되돌리기 가능).

그래프 모델
  (:Paper {pid, arxiv, openalex_id, s2_id, title, year, year_openalex, venue, cited_by_openalex, citations_s2, tldr, abstract, role})
    pid = arXiv ID가 있으면 그것, 없으면 OpenAlex W ID. role = seed | follow_up | foundation
  (:Author {aid, s2_id, name})-[:AUTHORED {position}]->(:Paper)   aid = S2 저자 ID, 없으면 'OA:'+OpenAlex 저자 ID
  (:Paper)-[:CITES {in_s2, in_openalex, s2_intents, s2_influential, labels, label_source,
                     labels_rule, labels_claude, labels_human, note}]->(:Paper)
    labels = 사람 > Claude > 규칙 순으로 고른 라벨. labels_claude·labels_human·note는 값이 있는 관계에만 저장된다.
  (:CitationContext {cid, text, idx})-[:FROM]->(:Paper citing), -[:ABOUT]->(:Paper cited)
모든 노드에 project='paper_lineage' 속성을 붙여, 같은 DB의 다른 실습 데이터와 섞여도 이것만 지울 수 있다.

입력
  data/openalex_seed_works.json                         (공개, OpenAlex CC0)
  data_private/s2_seed_graph.json                       (collect_papers.py가 만든 S2 결과)
  data_private/openalex_seed_works_with_abstracts.json  (있으면 초록 추가)
  data/citation_labels_draft.csv                        (규칙·Claude 라벨)
  data_private/expanded/citation_labels_review.csv      (있으면 사람 검수 라벨을 얹는다)
접속정보: 환경변수 NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, (선택) NEO4J_DATABASE. .env 파일이 있으면 읽는다.

실행
  python scripts/load_neo4j.py --set expanded     # dry-run(기본): 접속 없이 행 수만
  python scripts/load_neo4j.py --set expanded --verify                               # 원본과 DB 대조 (읽기 전용)
  python scripts/load_neo4j.py --set expanded --execute --confirm-database neo4j     # MERGE 적재
  python scripts/load_neo4j.py --set expanded --rebuild --confirm-database neo4j     # 이 프로젝트 노드를 지우고 다시 적재
  python scripts/load_neo4j.py --reset-only --confirm-database neo4j                 # 지우기만

"""
from collections import Counter                                  # 원본의 키 중복 확인
import argparse
import csv
import json
import os
import sys
from pathlib import Path

from neo4j import GraphDatabase

import run_modes

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lineage.config import load_env  # noqa: E402

TAG = "paper_lineage"


# ==============================================================
# (인용, 피인용) → 라벨 행. 규칙·Claude 라벨(초벌 CSV)에 검수 화면의 사람 라벨을 얹는다.
# 입력: 없음 / 반환: (라벨, 사용한 출처)
# ==============================================================
def read_labels():
    draft = ROOT / "data" / "citation_labels_draft.csv"
    with draft.open(encoding="utf-8-sig") as f:
        labels = {(r["citing_arxiv"], r["cited_arxiv"]): dict(r) for r in csv.DictReader(f)}
    names, review = [draft.name], ROOT / "data_private" / "expanded" / "citation_labels_review.csv"
    if review.exists():
        with review.open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                human = reviewed_labels(r)
                if human:
                    labels.setdefault((r["citing_pid"], r["cited_pid"]), {})["human_label"] = human
        names.append(review.name)
    return labels, " + ".join(names)


# ==============================================================
# 검수 행의 사람 라벨. 검수 전이면 빈 문자열. 'Y'(LLM 라벨 승인)인데 human_label이 비면 LLM 라벨.
# 입력: 검수 행 / 반환: 사람 라벨 문자열
# ==============================================================
def reviewed_labels(row):
    human = (row.get("human_label") or "").strip()
    if not human and (row.get("human_ok") or "").strip() == "Y":
        human = (row.get("llm_labels") or "").strip()
    return human


# ==============================================================
# 출처별 라벨과 실제로 쓸 라벨. 우선순위 human > claude > rule. 다른 출처의 라벨은 지우지 않는다.
# 입력: 라벨, 인용 문장, 별칭, 규칙 단계(기본 R0), 피인용 정보 / 반환: {labels, label_source, labels_rule, labels_claude, ...}
# ==============================================================
def split_labels(lab, contexts, alias_list, level="R0", target=None):
    from rule_labels import label_edge
    parts = lambda text: [x for x in (text or "").split("|") if x]  # noqa: E731
    checked = lab.get("claude_checked") == "Y"
    claude = parts(lab.get("claude_labels")) if checked else []
    # 검수 표시가 없는 claude_labels 열은 규칙 초벌과 같은 값이라 규칙 라벨로 본다
    rule = parts(lab.get("rule_labels" if checked else "claude_labels")) or label_edge(contexts, alias_list, level, target)
    human = parts(lab.get("human_label"))
    final, source = (human, "human") if human else (claude, "claude") if claude else (rule, "rule")
    return {"labels": final, "label_source": source, "labels_rule": rule,
            "labels_claude": claude or None, "labels_human": human or None}


# ==============================================================
# 시드 33편 형식을 공통 형식(oa_rows, s2)으로 바꾼다.
# 입력: 없음 / 반환: (논문 행, S2 자료)
# ==============================================================
def read_seed():
    oa = json.loads((ROOT / "data" / "openalex_seed_works.json").read_text(encoding="utf-8"))
    s2 = json.loads((ROOT / "data_private" / "s2_seed_graph.json").read_text(encoding="utf-8"))
    abs_path = ROOT / "data_private" / "openalex_seed_works_with_abstracts.json"
    abstracts = {}
    if abs_path.exists():
        abstracts = {w["arxiv"]: w.get("abstract") for w in json.loads(abs_path.read_text(encoding="utf-8"))}
    rows = [{"pid": w["arxiv"], "openalex": w["openalex"], "title": w["title"], "year": w["year"],
             "cited_by": w["cited_by"], "role": "seed", "authors": w["authors"], "refs_internal": w["refs_internal"],
             "abstract": abstracts.get(w["arxiv"])} for w in oa]
    papers = [dict(p, pid=p["arxiv"]) for p in s2["papers"]]
    return rows, {"papers": papers, "edges": s2["edges"]}


# ==============================================================
# 확장 수집 자료를 읽는다.
# 입력: 없음 / 반환: (논문 행, S2 자료)
# ==============================================================
def read_expanded():
    rows = json.loads((ROOT / "data_private" / "expanded" / "openalex_with_abstracts.json").read_text(encoding="utf-8"))
    s2 = {"papers": [], "edges": []}
    # 확장 S2 결과(없거나 일부만 있을 수 있음) + 시드 S2 결과를 합친다. 같은 엣지는 확장 쪽 우선.
    for p in (ROOT / "data_private" / "expanded" / "s2_graph.json",
              ROOT / "data_private" / "expanded" / "s2_graph.partial.json"):
        if p.exists():
            s2 = json.loads(p.read_text(encoding="utf-8"))
            print(f"S2 확장 결과 사용: {p.name} (논문 {len(s2['papers'])}, 엣지 {len(s2['edges'])})")
            break
    seed_p = ROOT / "data_private" / "s2_seed_graph.json"
    if seed_p.exists():
        seed = json.loads(seed_p.read_text(encoding="utf-8"))
        have_p = {p["pid"] for p in s2["papers"]}
        have_e = {(e["citing"], e["cited"]) for e in s2["edges"]}
        s2["papers"] += [dict(p, pid=p["arxiv"]) for p in seed["papers"] if p["arxiv"] not in have_p]
        s2["edges"] += [e for e in seed["edges"] if (e["citing"], e["cited"]) not in have_e]
    return rows, s2


# ==============================================================
# 제목 비교를 위해 글자·숫자만 남긴다.
# 입력: 제목 / 반환: 비교용 제목
# ==============================================================
def norm_title(t):
    import re
    return re.sub(r"[^a-z0-9]", "", (t or "").lower())


# ==============================================================
# 제목(정규화)이 같거나 S2 논문 ID가 같은 행을 한 묶음으로 만든다. S2는 제목 표기가 달라도 같은 논문에 같은 ID를 준다.
# 입력: 논문 행, S2 자료 / 반환: 행 묶음 목록
# ==============================================================
def same_paper_groups(rows, s2):
    s2_of = {p["pid"]: p.get("s2") for p in s2["papers"]}
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, r in enumerate(rows):
        for key in (("title", norm_title(r.get("title"))), ("s2", s2_of.get(r["pid"]))):
            if key[1]:
                parent[find(i)] = find(first.setdefault(key, i))
    groups = {}
    for i, r in enumerate(rows):
        groups.setdefault(find(i), []).append(r)
    return list(groups.values())


# ==============================================================
# OpenAlex가 같은 논문에 work ID를 두 개 준 경우(arXiv판·학회판 등) 제목 또는 S2 논문 ID로 합친다.
# 대표 pid 우선순위: seed > arXiv ID > 피인용 많은 쪽. 엣지·S2 결과의 pid도 대표로 바꾼다.
# 입력: 논문 행, S2 자료 / 반환: (논문 행, S2 자료, 바뀐 pid 표)
# ==============================================================
def dedupe(rows, s2):
    alias = {}
    keep = []
    for g in same_paper_groups(rows, s2):
        if len(g) == 1:
            keep += g
            continue
        g.sort(key=lambda r: (r.get("role") != "seed", not r["pid"][:1].isdigit(), -(r.get("cited_by") or 0)))
        rep = dict(g[0])
        refs = list(rep.get("refs_internal") or [])
        for other in g[1:]:
            alias[other["pid"]] = rep["pid"]
            refs += other.get("refs_internal") or []
            rep["cited_by"] = max(rep.get("cited_by") or 0, other.get("cited_by") or 0)
            rep["abstract"] = rep.get("abstract") or other.get("abstract")
        rep["refs_internal"] = list(dict.fromkeys(refs))
        rep["merged_pids"] = [o["pid"] for o in g[1:]]
        keep.append(rep)
    if not alias:
        return rows, s2, {}
    m = lambda x: alias.get(x, x)  # noqa: E731
    for r in keep:
        r["refs_internal"] = list(dict.fromkeys(m(x) for x in r.get("refs_internal") or [] if m(x) != r["pid"]))
    seen_p, papers = set(), []
    for p in s2["papers"]:
        pid = m(p["pid"])
        if pid not in seen_p:
            seen_p.add(pid)
            papers.append(dict(p, pid=pid))
    edges = {}
    for e in s2["edges"]:
        k = (m(e["citing"]), m(e["cited"]))
        if k[0] == k[1]:
            continue
        if k not in edges or (len(e.get("contexts") or []) > len(edges[k].get("contexts") or [])):
            edges[k] = dict(e, citing=k[0], cited=k[1])
    print(f"중복 합침: {len(alias)}개 pid를 대표 논문으로 합침")
    return keep, {"papers": papers, "edges": list(edges.values())}, alias


# ==============================================================
# 라벨의 pid를 대표로 바꾼다. 두 쌍이 하나가 되면 사람 > Claude 검수 > 그 밖의 순으로 남긴다.
# 입력: 라벨, 바뀐 pid 표 / 반환: 라벨
# ==============================================================
def merge_labels(labels, alias):
    rank = lambda v: (bool(v.get("human_label")), v.get("claude_checked") == "Y")  # noqa: E731
    merged = {}
    for (a, b), v in labels.items():
        key = (alias.get(a, a), alias.get(b, b))
        if key not in merged or rank(v) > rank(merged[key]):
            merged[key] = v
    return merged


# ==============================================================
# 적재할 행을 만든다.
# 입력: 논문 행, S2 자료, 라벨 / 반환: (논문, 저자, 인용, 인용 문장)
# ==============================================================
def build_rows(rows, s2, labels, rule_level="R0"):
    from rule_labels import aliases, target_info
    rows, s2, alias = dedupe(rows, s2)
    labels = merge_labels(labels, alias)
    s2_by = {p["pid"]: p for p in s2["papers"]}
    papers, authors = [], []
    for r in rows:
        p = s2_by.get(r["pid"], {})
        is_arxiv = r["pid"][:1].isdigit()
        papers.append({
            "pid": r["pid"], "arxiv": r["pid"] if is_arxiv else None, "openalex_id": r.get("openalex"),
            "s2_id": p.get("s2"), "title": p.get("title") or r.get("title"), "year": p.get("year") or r.get("year"),
            "year_openalex": r.get("year"), "venue": p.get("venue"), "citations_s2": p.get("citations"),
            "cited_by_openalex": r.get("cited_by"), "tldr": p.get("tldr"), "abstract": r.get("abstract"),
            "role": r.get("role"), "merged_pids": r.get("merged_pids") or [], "url": f"https://arxiv.org/abs/{r['pid']}" if is_arxiv else f"https://openalex.org/{r.get('openalex')}",
        })
        if p.get("authors"):
            authors += [{"aid": a[1], "s2_id": a[1], "name": a[0], "pid": r["pid"], "position": i}
                        for i, a in enumerate(p["authors"]) if a[1]]
        else:
            authors += [{"aid": "OA:" + a[1], "s2_id": None, "name": a[0], "pid": r["pid"], "position": i}
                        for i, a in enumerate(r.get("authors") or []) if a[1]]
    oa_edges = {(r["pid"], x) for r in rows for x in r.get("refs_internal") or []}
    s2_edges = {(e["citing"], e["cited"]): e for e in s2["edges"]}
    meta = {r["pid"]: (r.get("title"), (s2_by.get(r["pid"]) or {}).get("authors") or r.get("authors")) for r in rows}
    year_of = {r["pid"]: (s2_by.get(r["pid"]) or {}).get("year") or r.get("year") for r in rows}
    cites, contexts = [], []
    for key in sorted(set(s2_edges) | oa_edges):
        if key[0] == key[1] or key[0] not in meta or key[1] not in meta:
            continue
        e = s2_edges.get(key, {})
        lab = labels.get(key, {})
        cites.append({
            "citing": key[0], "cited": key[1], "in_s2": key in s2_edges, "in_openalex": key in oa_edges,
            "s2_intents": e.get("intents") or [], "s2_influential": bool(e.get("influential")),
            "note": lab.get("note_ko") or None,
            **split_labels(lab, e.get("contexts") or [], aliases(*meta[key[1]]), rule_level,
                           target_info(*meta[key[1]], year_of.get(key[1])) if rule_level != "R0" else None),
        })
        for i, c in enumerate(e.get("contexts") or []):
            contexts.append({"cid": f"{key[0]}>{key[1]}#{i}", "citing": key[0], "cited": key[1], "idx": i, "text": c})
    return papers, authors, cites, contexts


# ==============================================================
# 쓰기 전에 원본 행을 검증한다: 키 중복, 가리키는 대상이 없는 행
# 입력: build_rows 결과 / 반환: 문제 목록 (비어 있으면 통과)
# ==============================================================
def source_problems(papers, authors, cites, contexts) -> list[str]:
    pids = {p["pid"] for p in papers}
    pairs = {(c["citing"], c["cited"]) for c in cites}
    problems = []
    for name, keys in (("논문 pid", [p["pid"] for p in papers]), ("인용 쌍", [(c["citing"], c["cited"]) for c in cites]),
                       ("인용 문장 cid", [c["cid"] for c in contexts])):
        problems += [f"{name} 중복: {key}" for key, n in Counter(keys).items() if n > 1]
    problems += [f"저자 {a['aid']}: 없는 논문 {a['pid']}" for a in authors if a["pid"] not in pids]
    problems += [f"인용 {a}>{b}: 없는 논문" for a, b in pairs if a not in pids or b not in pids]
    problems += [f"인용 문장 {c['cid']}: 없는 인용" for c in contexts if (c["citing"], c["cited"]) not in pairs]
    return problems


# ==============================================================
# 지우면 유료 재임베딩이 필요한 본문(Chunk·Page)과 임베딩이 이 프로젝트에 있는지 읽기만 해서 센다.
# 입력: 세션 / 반환: {"Chunk": 개수, "Page": 개수, "임베딩이 있는 노드": 개수} 중 0보다 큰 것만
# ==============================================================
def protected_counts(session) -> dict:
    rows = session.run("""MATCH (n {project:$t})
                          RETURN sum(CASE WHEN n:Chunk THEN 1 ELSE 0 END) AS chunks,
                                 sum(CASE WHEN n:Page THEN 1 ELSE 0 END) AS pages,
                                 sum(CASE WHEN n.embedding IS NOT NULL THEN 1 ELSE 0 END) AS embedded""", t=TAG).data()
    row = rows[0] if rows else {}
    found = {"Chunk": row.get("chunks") or 0, "Page": row.get("pages") or 0, "임베딩이 있는 노드": row.get("embedded") or 0}
    return {k: v for k, v in found.items() if v}


# ==============================================================
# --allow-delete-fulltext 는 --rebuild·--reset-only 와만 쓴다.
# 입력: 실행 방식, 옵션 값 / 반환: 없음(잘못 쓰면 멈춤)
# ==============================================================
def check_allow_option(mode: str, allow: bool) -> None:
    if allow and mode not in ("rebuild", "reset_only"):
        raise SystemExit("--allow-delete-fulltext 는 --rebuild 나 --reset-only 와 함께만 쓸 수 있습니다.")


# ==============================================================
# 이 프로젝트의 노드를 지운다. 본문(Chunk·Page)이나 임베딩이 있으면 allow_fulltext 가 아닌 한 하나도 지우지 않고 멈춘다.
# 입력: 세션, 본문·임베딩 삭제 허용 여부 / 반환: 없음
# ==============================================================
def reset(session, allow_fulltext=False):
    kept = protected_counts(session)
    if kept and not allow_fulltext:
        found = ", ".join(f"{k} {v:,}개" for k, v in kept.items())
        raise SystemExit(
            f"지우지 않았습니다. 이 프로젝트에 본문·임베딩이 있습니다: {found}. "
            "지우면 load_fulltext.py·build_vector_index.py 를 다시 돌려야 하고 OpenAI 임베딩 비용이 듭니다. "
            "논문·인용 라벨만 다시 쓰려면 --rebuild 대신 --execute 를 쓰세요(MERGE 로 덮어쓰고 지우지 않음). "
            "정말 모두 지우려면 --allow-delete-fulltext 를 함께 주세요.")
    if kept:
        print("본문·임베딩 삭제 허용:", ", ".join(f"{k} {v:,}개" for k, v in kept.items()))
    n = 0
    while True:  # 큰 그래프도 메모리 문제 없이 지우도록 나눠서 삭제
        k = session.run("MATCH (n {project:$t}) WITH n LIMIT 5000 DETACH DELETE n RETURN count(n) AS n", t=TAG).single()["n"]
        n += k
        if k == 0:
            break
    print(f"삭제한 노드: {n}")


# ==============================================================
# 행을 묶음으로 나눈다.
# 입력: 행, 묶음 크기 / 반환: 묶음 생성기
# ==============================================================
def chunks(rows, n=2000):
    for i in range(0, len(rows), n):
        yield rows[i:i + n]


# ==============================================================
# Neo4j 에 적재한다.
# 입력: 세션, 논문, 저자, 인용, 인용 문장 / 반환: 없음
# ==============================================================
def load(session, papers, authors, cites, contexts):
    for q in ("CREATE CONSTRAINT paper_pid IF NOT EXISTS FOR (p:Paper) REQUIRE p.pid IS UNIQUE",
              "CREATE CONSTRAINT author_aid IF NOT EXISTS FOR (a:Author) REQUIRE a.aid IS UNIQUE",
              "CREATE CONSTRAINT ctx_cid IF NOT EXISTS FOR (c:CitationContext) REQUIRE c.cid IS UNIQUE"):
        session.run(q)
    for part in chunks(papers):
        session.run("UNWIND $rows AS r MERGE (p:Paper {pid:r.pid}) SET p += r, p.project=$t", rows=part, t=TAG)
    for part in chunks(authors):
        session.run("""UNWIND $rows AS r MERGE (a:Author {aid:r.aid}) SET a.name=r.name, a.s2_id=r.s2_id, a.project=$t
                       WITH a, r MATCH (p:Paper {pid:r.pid})
                       MERGE (a)-[w:AUTHORED]->(p) SET w.position=r.position""", rows=part, t=TAG)
    for part in chunks(cites):
        session.run("""UNWIND $rows AS r MATCH (a:Paper {pid:r.citing}), (b:Paper {pid:r.cited})
                       MERGE (a)-[c:CITES]->(b)
                       SET c.in_s2=r.in_s2, c.in_openalex=r.in_openalex, c.s2_intents=r.s2_intents,
                           c.s2_influential=r.s2_influential, c.labels=r.labels, c.label_source=r.label_source,
                           c.labels_rule=r.labels_rule, c.labels_claude=r.labels_claude, c.labels_human=r.labels_human,
                           c.note=r.note""", rows=part)
    for part in chunks(contexts):
        session.run("""UNWIND $rows AS r MATCH (a:Paper {pid:r.citing}), (b:Paper {pid:r.cited})
                       MERGE (c:CitationContext {cid:r.cid}) SET c.text=r.text, c.idx=r.idx, c.project=$t
                       MERGE (c)-[:FROM]->(a) MERGE (c)-[:ABOUT]->(b)""", rows=part, t=TAG)
    stats = session.run("MATCH (n {project:$t}) WITH labels(n)[0] AS l, count(*) AS n RETURN l, n ORDER BY l", t=TAG).data()
    rels = session.run("MATCH (:Paper {project:$t})-[c:CITES]->() RETURN count(c) AS n", t=TAG).single()["n"]
    print("노드:", {x["l"]: x["n"] for x in stats}, "| CITES:", rels)


# ==============================================================
# 원본에서 기대하는 개수와 DB 의 개수를 읽기 전용으로 대조
# 입력: session, build_rows 결과 / 반환: 대조 목록
# ==============================================================
def verify(session, papers, authors, cites, contexts) -> list:
    expected = {"Paper": len(papers), "Author": len({a["aid"] for a in authors}),
                "AUTHORED": len({(a["aid"], a["pid"]) for a in authors}), "CITES": len(cites),
                "CitationContext": len({c["cid"] for c in contexts}), "근거 연결 없는 CitationContext": 0}
    queries = {
        "Paper": "MATCH (n:Paper {project:$t}) RETURN count(n) AS n",
        "Author": "MATCH (n:Author {project:$t}) RETURN count(n) AS n",
        "AUTHORED": "MATCH (:Author {project:$t})-[r:AUTHORED]->() RETURN count(r) AS n",
        "CITES": "MATCH (:Paper {project:$t})-[r:CITES]->() RETURN count(r) AS n",
        "CitationContext": "MATCH (n:CitationContext {project:$t}) RETURN count(n) AS n",
        "근거 연결 없는 CitationContext": "MATCH (n:CitationContext {project:$t}) "
                                    "WHERE NOT (n)-[:FROM]->() OR NOT (n)-[:ABOUT]->() RETURN count(n) AS n"}
    actual = {name: session.execute_read(lambda tx: tx.run(q, t=TAG).single()["n"]) for name, q in queries.items()}
    return run_modes.compare(expected, actual)


# ==============================================================
# 적재 실행 (dry-run·verify·execute).
# 입력: 명령행 옵션 / 반환: 없음
# ==============================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["seed", "expanded"], default="seed")
    modes = run_modes.add_mode_args(ap, rebuild=True)
    modes.add_argument("--reset-only", action="store_true", help="이 프로젝트 노드를 지우기만 한다")
    ap.add_argument("--allow-delete-fulltext", action="store_true",
                    help="--rebuild·--reset-only 가 본문(Chunk·Page)과 임베딩까지 지우는 것을 허용(기본은 있으면 거부)")
    ap.add_argument("--rule-level", choices=["R0", "R1", "R2", "R3"], default="R0",
                    help="규칙 라벨 단계. 기본 R0는 지금 규칙 그대로. R1~R3는 UNCLEAR_TARGET 오탐을 줄이는 선택 규칙(docs/unclear_target_check_20261219.md)")
    args = ap.parse_args()
    mode = run_modes.resolve_mode(args)
    check_allow_option(mode, args.allow_delete_fulltext)
    load_env()
    labels, lab_name = read_labels()
    rows, s2 = read_seed() if args.set == "seed" else read_expanded()
    built = build_rows(rows, s2, labels, args.rule_level)
    counts = dict(zip(("Paper", "AUTHORED", "CITES", "CitationContext"), map(len, built)))
    print(f"세트 {args.set} | 라벨 파일 {lab_name} | {counts} | 방식 {mode} | 규칙 단계 {args.rule_level}")
    problems = source_problems(*built)
    for line in problems[:10]:
        print("  -", line)
    plan = {"set": args.set, "labels": lab_name, "rule_level": args.rule_level, "source_counts": counts, "source_problems": problems[:10]}
    if problems and mode in ("execute", "rebuild"):                   # 지우기(rebuild) 전에 멈춘다
        raise SystemExit(f"원본 검증 문제 {len(problems)}건이 있어 쓰지 않았습니다.")
    if mode == "dry_run":
        run_modes.write_report("load_neo4j", mode, plan)
        return
    drv = GraphDatabase.driver(os.environ["NEO4J_URI"], auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]))
    with drv, drv.session(database=os.environ.get("NEO4J_DATABASE") or None) as s:
        if mode == "verify":
            run_modes.finish_verify("load_neo4j", verify(s, *built))
            return
        run_modes.check_confirm(args.confirm, run_modes.database_name(s))
        if mode in ("rebuild", "reset_only"):
            reset(s, args.allow_delete_fulltext)
        if mode != "reset_only":
            load(s, *built)
    run_modes.write_report("load_neo4j", mode, plan)


if __name__ == "__main__":
    run_modes.guarded("load_neo4j", main)
