"""Fixed H2-N01 paired pilot. Default is an offline plan; no provider adapter is armed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

QID = "H2-N01"
ARMS = ("hybrid", "vector")
SCOPE = "paper-and-citation-only"
ROOT_NAME = "paired_h2_n01"
TARGETS_REQUIRED = ("Paper", "CitationContext")
SAFETY = "No provider dispatch: enforce outbound request envelope including NeMo before arming."


def question(root=ROOT):
    rows = json.loads((root / "data/check_v2.json").read_text(encoding="utf-8"))
    selected = [row for row in rows if row.get("id") == QID]
    if (len(selected) != 1 or selected[0].get("expected_status") != "ANSWERED"
            or not isinstance(selected[0].get("question"), str)
            or not selected[0]["question"].strip()):
        raise ValueError("fixed question is absent, duplicated, or changed")
    return selected[0]


def fingerprint(row, target_snapshot):
    frozen = dict(question=row, target_snapshot=target_snapshot, arms=ARMS, scope=SCOPE, version=1)
    return hashlib.sha256(json.dumps(frozen, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def attest_docker(info, ports):
    """Assert the named active local Docker container owns the exact loopback Bolt mapping."""
    uri = info["uri"]
    port = uri.rsplit(":", 1)[1]
    expected = [{"HostIp": "127.0.0.1", "HostPort": port}]
    if ports != expected:
        raise ValueError("isolated Docker Bolt port differs from descriptor")


def verified_local_descriptor(path):
    from lineage.local_path_demo import read_local_connection

    info = read_local_connection(path)
    docker = Path("/usr/local/bin/docker")
    if not docker.is_file():
        docker = Path.home() / ".docker/bin/docker"
    if not docker.is_file():
        raise ValueError("local Docker executable not available")
    # Explicit Desktop Unix socket: ignores ambient DOCKER_HOST and context.
    socket = Path.home() / ".docker/run/docker.sock"
    if not socket.is_socket():
        raise ValueError("local Docker socket not available")
    # Only the port mapping is read, not environment or secrets. Never print raw output.
    cmd = [str(docker), "-H", f"unix://{socket}", "inspect", "--type=container",
           "--format", '{{.State.Running}}{{"\t"}}{{json (index .NetworkSettings.Ports "7687/tcp")}}',
           info["container"]]
    result = subprocess.run(cmd, check=True, timeout=5, capture_output=True, text=True)
    running, encoded = result.stdout.strip().split("\t", 1)
    if running != "true":
        raise ValueError("isolated Docker container is not running")
    attest_docker(info, json.loads(encoded))
    return info


def preflight(session):
    from lineage.config import EMBEDDING_DIMENSION, PROJECT_TAG
    from scripts.vector_readiness import SHOW, TARGETS, status

    def read(query, **params):
        return session.execute_read(lambda tx: tx.run(query, **params).data())

    databases = read("CALL db.info() YIELD name RETURN name")
    if databases != [{"name": "neo4j"}]:
        raise ValueError("unexpected database")
    indexes = read(SHOW)
    errors = []
    for label, name in (("Paper", "paper_embedding"), ("CitationContext", "ctx_embedding")):
        if status(indexes, name, EMBEDDING_DIMENSION) != "정상":
            errors.append(name + " missing/offline/wrong schema")
        query = (TARGETS[label] + " WITH DISTINCT n RETURN count(n) AS total, "
                 "count(n.embedding) AS embedded, "
                 "count(CASE WHEN size(n.embedding) <> $d THEN 1 END) AS wrong")
        rows = read(query, t=PROJECT_TAG, d=EMBEDDING_DIMENSION)
        if (len(rows) != 1 or type(rows[0].get("total")) is not int or rows[0]["total"] <= 0
                or rows[0].get("embedded") != rows[0]["total"] or rows[0].get("wrong") != 0):
            errors.append(label + " empty/missing/malformed vectors")
    return errors


def _mode(path, expected):
    return stat.S_IMODE(path.lstat().st_mode) == expected and not path.is_symlink()


def _record(path, value):
    data = (json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n").encode()
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    dfd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def run_locked_pair(directory, manifest, dispatch, failure_count):
    """Synthetic orchestration contract. Dispatch is intentionally never supplied by CLI."""
    if directory.name != ROOT_NAME or not re.fullmatch(r"[a-f0-9]{64}", manifest):
        raise ValueError("pilot namespace or manifest invalid")
    if not directory.exists():
        directory.mkdir(mode=0o700)
    if not directory.is_dir() or not _mode(directory, 0o700):
        raise ValueError("pilot directory must be private")
    allowed = {f"{arm}.{state}.json" for arm in ARMS for state in ("started", "settled")}
    allowed.add(".lock")
    lock = directory / ".lock"
    _record(lock, {"manifest": manifest})
    try:
        files = set(x.name for x in directory.iterdir())
        if files - allowed:
            raise ValueError("foreign or duplicate checkpoint record")
        records = {}
        for arm in ARMS:
            for state in ("started", "settled"):
                name = f"{arm}.{state}.json"
                if name not in files:
                    continue
                path = directory / name
                if not path.is_file() or not _mode(path, 0o600):
                    raise ValueError("pilot checkpoint must be private")
                data = json.loads(path.read_text())
                required = {"id": QID, "arm": arm, "state": state, "manifest": manifest}
                if data != required:
                    raise ValueError("checkpoint mismatch")
                records[arm, state] = data
        if any((arm,"started") in records and (arm,"settled") not in records for arm in ARMS):
            raise ValueError("previous attempt unsettled: no automatic replay")
        if (("vector","started") in records and ("hybrid","settled") not in records
                or any((arm,"settled") in records and (arm,"started") not in records for arm in ARMS)):
            raise ValueError("out-of-order checkpoint")
        events = []
        for arm in ARMS:
            if (arm,"settled") in records:
                continue
            entry = dict(id=QID, arm=arm, manifest=manifest)
            _record(directory / f"{arm}.started.json", dict(entry, state="started"))
            before = failure_count()
            result = dispatch(QID, arm)
            if failure_count() != before or result is not True:
                raise ValueError("arm uncertain or failed; do not dispatch next arm")
            _record(directory / f"{arm}.settled.json", dict(entry, state="settled"))
            events.append(arm)
        return events
    finally:
        lock.unlink()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--execute", action="store_true")
    actions.add_argument("--verify-local", type=Path, metavar="DESCRIPTOR")
    args = p.parse_args(argv)
    row = question()
    print(json.dumps(dict(id=QID, question=row["question"], arms=ARMS, workflows=2, scope=SCOPE,
                          known_case_only=True, body_included=False, provider_dispatch=False,
                          langfuse=False, billing_usd_current_run=0), ensure_ascii=False))
    if args.execute:
        print(SAFETY)
        return 2
    if args.verify_local:
        from neo4j import GraphDatabase, READ_ACCESS
        try:
            info = verified_local_descriptor(args.verify_local)
            with GraphDatabase.driver(info["uri"], auth=(info["user"],info["password"]),
                                      connection_timeout=3,max_transaction_retry_time=0,
                                      notifications_min_severity='OFF') as driver:
                with driver.session(database=info["database"],default_access_mode=READ_ACCESS) as session:
                    errors = preflight(session)
            print(json.dumps({"readiness": "blocked" if errors else "local_vectors_ready", "errors": errors}))
            return 2 if errors else 0
        except Exception as exc:
            print(json.dumps({"readiness":"blocked","failure_type":type(exc).__name__}))
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
