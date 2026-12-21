"""명시적으로 격리한 루프백 Neo4j의 인용 경로만 읽는다. .env와 모델을 사용하지 않는다."""
from pathlib import Path
import json
import re
import stat
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]


def read_local_connection(path):
    """생성된 격리 컨테이너의 비공개 연결 파일만 허용한다."""
    name = path.parent.name
    expected = ROOT / "data_private/local_validation" / name / "connection.json"
    if (path.resolve() != expected or not re.fullmatch(r"plg-preapi-[a-z0-9]+", name)
            or path.is_symlink() or not path.is_file() or stat.S_IMODE(path.stat().st_mode) != 0o600):
        raise ValueError("0600 로컬 검증 컨테이너 연결 파일만 허용합니다.")
    data = json.loads(path.read_text(encoding="utf-8"))
    if (not isinstance(data, dict)
            or data.get("container") != name
            or data.get("database") != "neo4j" or data.get("user") != "neo4j"
            or not re.fullmatch(r"bolt://127\.0\.0\.1:[0-9]{4,5}", data.get("uri", ""))
            or not 1024 <= int(data["uri"].rsplit(":", 1)[1]) <= 65535
            or not isinstance(data.get("password"), str) or not data["password"]):
        raise ValueError("새 로컬 검증 컨테이너의 루프백 연결만 허용합니다.")
    return data


DEMO_QUESTION = "CRAG에서 REALM까지 인용 두 단계로 연결되는 경로가 있나요?"


def arxiv(pid):
    return f"https://arxiv.org/abs/{pid}" if re.fullmatch(r"\d{4}\.\d{4,5}", pid) else None


def explicit_sequence(question, resolve):
    """An explicit bracketed sequence requests that exact traversal, not a reversed citation."""
    matches = re.findall(r"\[([^\[\]\n]{1,240})\]", question)
    sequences = [part for part in matches if "→" in part]
    if len(sequences) != 1:
        return None
    labels = [part.strip() for part in sequences[0].split("→")]
    if not 3 <= len(labels) <= 4 or any(not label or len(label) > 72 for label in labels):
        return None
    options = [list(dict.fromkeys(resolve(label))) for label in labels]
    if any(len(ids) != 1 for ids in options):
        return None
    sequence = [ids[0] for ids in options]
    if len(set(sequence)) != len(sequence):
        return None
    return sequence


def prioritize_explicit_path(question, paths, resolve):
    sequence = explicit_sequence(question, resolve)
    return prioritize_sequence(paths, sequence)


def prioritize_sequence(paths, sequence):
    return sorted(paths, key=lambda path: path.get("paper_ids") != sequence) if sequence else paths


def load_paths(connection: Path, question: str):
    """정상 앱 연결·라우팅을 호출하지 않고 같은 읽기 세션에서 경로와 공개 제목만 조회."""
    from neo4j import GraphDatabase, READ_ACCESS
    from lineage import config, query_log, search, tracing

    if not question.strip() or len(question) > 400:
        raise ValueError("1~400자의 질문이 필요합니다.")
    data = read_local_connection(connection)
    with patch.object(query_log, "write"), patch.object(tracing, "_get_client", return_value=None):
        with GraphDatabase.driver(data["uri"], auth=(data["user"], data["password"]),
                                  connection_timeout=5, max_transaction_retry_time=0,
                                  notifications_min_severity="OFF") as driver:
            with driver.session(database=data["database"], default_access_mode=READ_ACCESS) as session:
                def resolve(name):
                    if arxiv(name):
                        return session.execute_read(lambda tx: tx.run(
                            "MATCH (p:Paper {pid:$id, project:$tag}) RETURN DISTINCT p.pid AS id",
                            id=name, tag=config.PROJECT_TAG).value("id"))
                    return search.link_entities(session, name)[0]

                sequence = explicit_sequence(question, resolve)
                paths = search.citation_path_search(session, question, linked=sequence)
                paths = prioritize_sequence(paths, sequence)[:5]
                ids = sorted({pid for p in paths for pid in p["paper_ids"]})
                records = session.execute_read(lambda tx: tx.run(
                    "UNWIND $ids AS pid MATCH (p:Paper {pid:pid,project:$tag}) RETURN p.pid AS id,p.title AS title",
                    ids=ids, tag=config.PROJECT_TAG).data()) if ids else []
    return paths, {r["id"]: r["title"] for r in records}
