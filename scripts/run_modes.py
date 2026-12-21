"""적재·평가 스크립트의 실행 방식. 플래그가 없으면 쓰지 않고(dry-run), 쓰기는 DB 이름을 확인한다.

참고: lite_project 저장소 tools/graph_load 의 dry-run / --verify / --execute / --rebuild.
"""
from contextlib import contextmanager
import json                                                                                                     # report.json
import os
import stat
import tempfile
import sys                                                                                                      # 실행한 방식 확인
import traceback                                                                                                # 실패 위치 출력
from datetime import datetime                                                                                   # 실행 폴더·파일 이름의 시각
from pathlib import Path                                                                                        # 경로

ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "logs" / "graph_load"                                                                         # 실행 기록 (Git 제외)


# ==============================================================
# 실행 방식 인자를 추가
# 입력: ArgumentParser, 확인 인자 이름, rebuild 지원 여부 / 반환: 상호 배타 묶음
# ==============================================================
def add_mode_args(parser, confirm: str = "--confirm-database", rebuild: bool = False):
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="쓰지 않고 계획만 (기본)")
    mode.add_argument("--verify", action="store_true", help="읽기 전용으로 원본과 DB를 대조")
    mode.add_argument("--execute", action="store_true", help="DB에 쓴다")
    if rebuild:
        mode.add_argument("--rebuild", action="store_true", help="이 프로젝트 노드를 지우고 다시 적재")
    parser.add_argument(confirm, dest="confirm", help="쓰기 대상 이름을 다시 적어 확인")
    return mode


# ==============================================================
# 인자에서 실행 방식을 결정
# 입력: args / 반환: dry_run | verify | execute | rebuild | reset_only
# ==============================================================
def resolve_mode(args) -> str:
    for name in ("verify", "execute", "rebuild", "reset_only"):
        if getattr(args, name, False):
            return name
    return "dry_run"


# ==============================================================
# 쓰기 전에 확인 값이 실제 대상 이름과 같은지 검사
# 입력: 확인 값, 접속한 DB(스키마) 이름 / 반환: 없음 (다르면 종료)
# ==============================================================
def check_confirm(confirm: str | None, actual: str) -> None:
    if confirm != actual:
        raise SystemExit(f"쓰기 중단: 확인 인자에 대상 이름 '{actual}' 을 적어야 합니다.")


# ==============================================================
# 접속한 Neo4j DB 이름
# 입력: session / 반환: 이름
# ==============================================================
def database_name(session) -> str:
    return session.run("CALL db.info() YIELD name").single()["name"]


# ==============================================================
# 기대 값과 실제 값을 항목별로 대조
# 입력: {항목: 기대}, {항목: 실제} / 반환: [{name, expected, actual, ok}]
# ==============================================================
def compare(expected: dict, actual: dict) -> list:
    return [{"name": k, "expected": v, "actual": actual.get(k), "ok": actual.get(k) == v} for k, v in expected.items()]


# ==============================================================
# 실행 폴더를 새로 만들고 report.json 을 기록 (덮어쓰지 않음)
# 입력: 스크립트 이름, 방식, 내용 / 반환: 파일 경로
# ==============================================================
def write_report(script: str, mode: str, report: dict, root: Path = RUN_ROOT) -> Path:
    folder = root / f"{datetime.now():%Y%m%d_%H%M%S_%f}_{script}_{mode}"
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "report.json"
    path.write_text(json.dumps({"script": script, "mode": mode, **report}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"실행 보고서: {path}")
    return path


# ==============================================================
# 대조 결과를 출력하고 보고서를 남긴 뒤, 하나라도 다르면 종료 코드 1
# 입력: 스크립트 이름, 대조 목록 / 반환: 없음
# ==============================================================
def finish_verify(script: str, checks: list) -> None:
    for c in checks:
        print(f"[{'OK' if c['ok'] else 'NG'}] {c['name']}: 기대 {c['expected']}, 실제 {c['actual']}")
    write_report(script, "verify", {"checks": checks})
    if not all(c["ok"] for c in checks):
        raise SystemExit(1)


# ==============================================================
# 스크립트 실행을 감싼다. 실패해도 report.json 을 남긴다. 종료 코드: 0 성공, 1 대조 불일치·안전장치 중단, 2 실행 실패
# 입력: 스크립트 이름, 실행 함수, 보고서 위치 / 반환: 없음
# 안전장치 중단(SystemExit 글)은 글을 남기고, 그 밖의 오류는 접속 정보가 섞일 수 있어 종류만 남긴다.
# ==============================================================
def guarded(script: str, main, root: Path = RUN_ROOT) -> None:
    mode = next((flag[2:] for flag in ("--verify", "--execute", "--rebuild", "--reset-only") if flag in sys.argv), "dry-run")
    try:
        main()
    except SystemExit as stop:
        if isinstance(stop.code, str):
            write_report(script, mode, {"ok": False, "stopped": stop.code}, root)
        raise
    except Exception as error:
        traceback.print_exc()
        write_report(script, mode, {"ok": False, "error_type": type(error).__name__}, root)
        raise SystemExit(2)


# ==============================================================
# 같은 이름의 결과 파일이 있으면 시각을 붙인 새 이름을 사용
# 입력: 원하는 경로 / 반환: 아직 없는 경로
# ==============================================================
def free_path(path: Path) -> Path:
    path = Path(path)
    if not path.exists():
        return path
    return path.with_name(f"{path.stem}_{datetime.now():%Y%m%d_%H%M%S_%f}{path.suffix}")


@contextmanager
def evaluation_lock(directory: Path, namespace: str):
    """Mac/Linux 프로세스 간 같은 평가 네임스페이스를 비차단 방식으로 예약한다."""
    if not namespace or Path(namespace).name != namespace or namespace in (".", ".."):
        raise SystemExit("평가 이름에 경로를 넣을 수 없습니다.")
    try:
        import fcntl
    except ImportError:
        raise SystemExit("이 실행 환경에서는 평가 중복 실행 방지 잠금을 사용할 수 없습니다.") from None
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f".{namespace}.eval.lock"
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise SystemExit("평가 잠금 파일이 일반 파일이 아닙니다.")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"같은 평가({namespace})가 이미 실행 중입니다. 새 호출을 시작하지 않았습니다.") from None
        yield
    finally:
        # 파일은 보존한다. 삭제/재생성하면 서로 다른 inode를 잠글 수 있다.
        os.close(fd)


def publish_json(path: Path, data, *, indent: int = 1) -> Path:
    """같은 디렉터리에 완성된 파일을 쓴 뒤 기존 결과를 덮어쓰지 않고 공개한다."""
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".eval-", delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(data, file, ensure_ascii=False, indent=indent, allow_nan=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
            os.link(temporary, path)  # 원자적으로 공개하며 대상이 있으면 실패한다.
        finally:
            temporary.unlink(missing_ok=True)
    return path


# ==============================================================
# 유료 호출이 있는 긴 작업의 중간 결과. 재시도하지 않으므로, 멈추면 같은 명령을 다시 실행해 이어 간다.
# 입력: 진행 파일, 설정 dict / get(키, 계산 함수)는 저장된 값이 있으면 계산하지 않는다.
# API 요청이 실패한 채 나온 값(검증 실패로 보류 등)은 저장하지 않고 멈춘다. 다 끝나면 finish()로 파일을 지운다.
# ==============================================================
class Progress:
    def __init__(self, path: Path, settings: dict):
        self.path, self.settings, self.done = Path(path), settings, {}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            number = 0
            try:
                with self.path.open(encoding="utf-8") as file:
                    for number, line in enumerate(file, 1):
                        saved = json.loads(line)
                        if not isinstance(saved, dict) or not {"settings", "key", "value"} <= saved.keys():
                            raise ValueError("missing fields")
                        if saved["settings"] != settings:
                            raise SystemExit(f"설정이 다른 진행 파일입니다. 기존 파일을 보존하고 다음 실행을 확인하세요: {self.path.name}")
                        key = saved["key"]
                        if not isinstance(key, str) or not key or key in self.done:
                            raise ValueError("empty or duplicate checkpoint key")
                        # 개행 없는 마지막 행은 기록이 끝났는지 보장할 수 없다.
                        if not line.endswith("\n"):
                            raise ValueError("unterminated checkpoint record")
                        self.done[key] = saved["value"]
            except (OSError, ValueError):
                raise SystemExit(f"진행 파일 읽기/형식 오류: {self.path.name} (줄 {number}). 기존 파일을 보존해 확인하기 전에는 재호출하지 않습니다.") from None
            print(f"이어서 실행: 저장된 {len(self.done)}건 ({self.path.name})", flush=True)

    def get(self, key: str, compute):
        from lineage import llm
        if key not in self.done:
            before = llm.FAILURES
            value = compute()
            if llm.FAILURES > before:
                raise SystemExit(f"API 요청이 실패해 {key}에서 멈췄습니다. 같은 명령을 다시 실행하면 이어서 진행합니다.")
            with self.path.open("a", encoding="utf-8") as file:
                file.write(json.dumps({"settings": self.settings, "key": key, "value": value}, ensure_ascii=False) + "\n")
                file.flush()
                os.fsync(file.fileno())
            self.done[key] = value
        return self.done[key]

    def finish(self) -> None:
        self.path.unlink(missing_ok=True)


# ==============================================================
# docs/api_usage.md 에 붙일 표 한 줄 (비용 단가는 그 문서의 식)
# 입력: 작업, 모델, 호출, 입력·출력·임베딩 토큰 / 반환: 출력한 줄. 단가를 모르는 모델은 '단가 기록 없음'
# ==============================================================
def usage_line(task: str, model: str, calls: int, prompt: int = 0, completion: int = 0, embedding: int = 0) -> str:
    known = model in ("gpt-5.4-mini", "text-embedding-3-small")
    cost = f"${(prompt * 0.75 + completion * 4.50 + embedding * 0.02) / 1e6:.4f}" if known else "단가 기록 없음"
    line = (f"| {datetime.now():%Y-%m-%d} | {task} | {model} | {calls:,} | {prompt:,} | {completion:,} | "
            f"{embedding:,} | {cost} |  |")
    print("사용량:", line)
    return line
