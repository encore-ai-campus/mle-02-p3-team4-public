"""최종 평가를 명령 하나로 돌린다. `docs/eval_protocol.md` 2절의 계획(세트별 2회, 결과 이름 final_ 접두)을 그대로 따른다.

  uv run python scripts/run_final.py                    # 계획만 출력 (호출 수·예상 비용). API 키가 없으면 --execute 를 줘도 이쪽
  uv run python scripts/run_final.py --execute          # 키가 있고 예상 비용이 상한 이하일 때만 실제 실행
  uv run python scripts/run_final.py --execute --max-usd 6 --only check2 extra

- 기본은 아무것도 호출하지 않는다(dry-run). 키가 없으면 실행하지 않고 이유를 알린다.
- 예상 비용(2회분)은 `docs/api_usage.md` 의 같은 세트 12-16·12-17 기록에서 가져온 추정이다. 청구액이 아니다.
  합이 상한(--max-usd, 기본 6.0)을 넘으면 아무것도 돌리지 않는다. 실행 중에는 단계마다 누적 추정치를 다시 확인한다.
- 이 스크립트는 DB 에 쓰지 않는다. 실제 실행 전 읽기 전용 점검(33편 본문/인덱스/gold)을 통과해야 한다.
- 실패한 단계에서 멈춘다. 이미 있는 final_ 결과는 현재 조건과 일치할 때만 건너뛴다.
- 결과 파일: data/eval_final_<세트>.json (eval_multi), data/eval_final_vector_only.json (벡터 단독)
"""
import argparse
import json
import math
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

RUNS = 2
DEFAULT_MAX_USD = 6.0                                    # 예상 합계 약 $4.4 에 여유를 둔 값


@dataclass(frozen=True)
class Step:
    key: str
    label: str
    calls: int                                           # 2회분 예상 호출 수
    usd: float                                           # 2회분 예상 비용
    out: str                                             # data/ 아래 결과 파일 이름
    cmd: tuple                                           # python 뒤에 올 인자


def _eval(set_name: str, calls: int, usd: float, label: str, extra=()) -> Step:
    name = f"final_{set_name}"
    return Step(set_name, label, calls, usd, f"eval_{name}.json",
                ("scripts/eval_multi.py", "--set", set_name, "--ranking", "rrf_rerank", "--runs", str(RUNS),
                 "--name", name, *extra))


# 호출 수·비용은 api_usage.md 의 같은 세트 2회 실행 기록 (본문은 1회 $0.11 x 2).
STEPS = (
    _eval("main", 371, 1.59, "기존 44문항 (튜닝에 쓴 세트)"),
    _eval("check2", 161, 0.70, "check_v2 20문항 (미튜닝)"),
    _eval("extra", 79, 0.32, "extra 10문항 (미튜닝)"),
    _eval("hop3", 45, 0.20, "3홉 5문항 (미튜닝, 12-19 추가, 문항당 비용은 check2 기준 추정)"),
    _eval("extra2", 100, 0.45, "extra2 15문항 (미튜닝, 12-19 추가, 문항당 비용은 check2 기준 추정)"),
    _eval("insufficient", 36, 0.16, "근거 부족 6문항 (헤드라인 미튜닝)"),
    _eval("heldout", 178, 0.79, "heldout 20문항 (튜닝에 쓴 세트)"),
    _eval("body", 48, 0.22, "본문 12문항 (튜닝에 쓴 세트)"),
    Step("vector", "벡터 단독 대 하이브리드 24문항", 145, 0.52, "eval_final_vector_only.json",
         ("scripts/vector_only_baseline.py", "--hybrid", "data/eval_final_main.json", "--runs", str(RUNS),
          "--out", "data/eval_final_vector_only.json")),
)
ORDER = [s.key for s in STEPS]


def has_key(env=None) -> bool:
    env = os.environ if env is None else env
    return bool((env.get("OPENAI_API_KEY") or "").strip())


def select(only=None) -> list:
    keys = list(only) if only else ORDER
    unknown = [k for k in keys if k not in ORDER]
    if unknown:
        raise SystemExit(f"알 수 없는 세트: {unknown} (가능: {ORDER})")
    return [s for s in STEPS if s.key in keys]


def valid_cap(value: float) -> bool:
    return math.isfinite(value) and value >= 0


def parse_cap(value: str) -> float:
    parsed = float(value)
    if not valid_cap(parsed):
        raise argparse.ArgumentTypeError("비용 상한은 0 이상의 유한한 금액이어야 합니다.")
    return parsed


def totals(steps) -> tuple:
    return sum(s.calls for s in steps), round(sum(s.usd for s in steps), 2)


def plan_text(steps, max_usd: float) -> str:
    calls, usd = totals(steps)
    lines = [f"{'세트':14}{'호출(2회)':>10}{'예상 $':>9}  결과 파일"]
    lines += [f"{s.key:14}{s.calls:>10}{s.usd:>9.2f}  data/{s.out}  ({s.label})" for s in steps]
    lines.append(f"{'합계':14}{calls:>10}{usd:>9.2f}  (상한 ${max_usd:.2f}, {'이하' if usd <= max_usd else '초과'})")
    lines.append("RAGAS·Judge·Guardrails 는 사용량 기록이 없어 이 합계에 없습니다. 검증 강화·본문 기준선 변경 후 비용은 재측정 전 추정치입니다.")
    return "\n".join(lines)


def decide(steps, max_usd: float, execute: bool, key_present: bool, data_dir: Path = ROOT / "data") -> tuple:
    """(실행할지, 이유). 실행하지 않는 이유를 항상 말한다."""
    if not valid_cap(max_usd):
        return False, "비용 상한은 0 이상의 유한한 금액이어야 합니다."
    keys = {s.key for s in steps}
    if "vector" in keys and "main" not in keys and not (data_dir / "eval_final_main.json").exists():
        return False, "vector 는 data/eval_final_main.json 이 있어야 합니다. main 을 먼저(또는 함께) 돌리세요."
    if not steps:
        return False, "돌릴 단계가 없습니다(이미 final_ 결과가 있거나 --only 가 비었습니다)."
    if not execute:
        return False, "계획만 출력했습니다(--execute 를 주면 실행)."
    if not key_present:
        return False, "OPENAI_API_KEY 가 없어 dry-run 으로 끝냈습니다."
    calls, usd = totals(steps)
    if usd > max_usd:
        return False, f"예상 ${usd:.2f} 가 상한 ${max_usd:.2f} 을 넘어 실행하지 않았습니다(--max-usd 로 올릴 수 있음)."
    return True, "실행합니다."


def prereq_text() -> str:
    return ("선행 조건(이 스크립트는 쓰지 않음): ① 33편 본문 임베딩·적재 `scripts/load_fulltext.py`(README '시드 33편으로 넓히기'), "
            "② `scripts/build_vector_index.py`(지금 DB 에는 임베딩이 없어 이것 없이는 질문이 모두 실패, `scripts/preflight.py` 로 확인), ③ 코드 커밋·청크 정책 `page-1200-200-noappx-v4` 고정, "
            "④ 설정은 실행 도중 바꾸지 않음. OPENAI_TEMPERATURE=0 으로 실행합니다.")


def inspect_results(steps, root=ROOT, env=None) -> dict:
    """선택된 결과(벡터 비교의 하이브리드 선행 결과 포함)를 읽기 전용으로 분류한다."""
    from eval_manifest import build_manifest
    from eval_multi import FILES

    env = {**(os.environ if env is None else env), "LINEAGE_RANKING": "rrf_rerank", "OPENAI_TEMPERATURE": "0"}
    keys = {s.key for s in steps}
    if "vector" in keys:
        keys.add("main")
    statuses = {}
    for step in STEPS:
        if step.key not in keys:
            continue
        path = root / "data" / step.out
        try:
            if path.is_symlink() or path.parent.is_symlink():
                statuses[step.key] = "malformed"
                continue
            if not path.exists():
                statuses[step.key] = "missing"
                continue
            if not path.is_file():
                statuses[step.key] = "malformed"
                continue
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                statuses[step.key] = "malformed"
                continue
            manifest = data.get("manifest")
            if manifest is not None and not isinstance(manifest, dict):
                statuses[step.key] = "malformed"
                continue
            names = (FILES[step.key] if step.key != "vector" else
                     ("hybrid_eval_v1.json", "out_of_scope_v0.json"))
            qs = []
            for name in names:
                questions_path = root / "data" / name
                if questions_path.is_symlink() or not questions_path.is_file():
                    raise ValueError("문항 파일을 읽을 수 없습니다.")
                qs.extend(json.loads(questions_path.read_text(encoding="utf-8")))
            expected = build_manifest(root, qs, RUNS, env)
            if manifest != expected:
                statuses[step.key] = "stale"
                continue
            rows = data.get("runs" if step.key != "vector" else "vector_runs")
            ids = {q["id"] for q in qs}
            complete = isinstance(rows, list) and len(rows) == RUNS and all(
                isinstance(run, dict) and isinstance(run.get("rows"), list)
                and len(run["rows"]) == len(ids)
                and {row["id"] for row in run["rows"]} == ids for run in rows
            )
            statuses[step.key] = "current" if complete else "malformed"
        except (OSError, ValueError, KeyError, TypeError):
            statuses[step.key] = "malformed"
    return statuses


def check_prerequisites(runner=subprocess.run) -> int:
    """DB 읽기만 수행한다. 첫 유료 호출 전에 실패하면 바로 종료."""
    env = {**os.environ, "OPENAI_TEMPERATURE": "0"}
    for cmd in (("scripts/preflight.py", "--require-body"), ("scripts/check_gold_in_db.py",)):
        result = runner([sys.executable, *cmd], cwd=ROOT, env=env)
        if result.returncode:
            print(f"선행 점검 실패: {cmd[0]} (유료 평가를 시작하지 않았습니다.)")
            return result.returncode
    return 0


def run(steps, max_usd: float, runner=subprocess.run) -> int:
    if not valid_cap(max_usd):
        print("비용 상한은 0 이상의 유한한 금액이어야 합니다.")
        return 3
    spent = 0.0
    env = {**os.environ, "OPENAI_TEMPERATURE": "0"}
    for s in steps:
        if spent + s.usd > max_usd:                              # 단계마다 누적 추정을 다시 본다
            print(f"중단: {s.key} 를 돌리면 누적 추정 ${spent + s.usd:.2f} 가 상한 ${max_usd:.2f} 을 넘습니다.")
            return 3
        print(f"== {s.key}: {s.label}", flush=True)
        r = runner([sys.executable, *s.cmd], cwd=ROOT, env=env)
        if r.returncode != 0:
            print(f"실패: {s.key} (종료 코드 {r.returncode}). 같은 명령을 다시 실행하면 끝난 세트는 건너뜁니다.")
            return r.returncode
        spent += s.usd
    print(f"끝. 누적 추정 ${spent:.2f}. 결과마다 docs/api_usage.md 에 한 줄을 더하세요(스크립트가 usage_line 으로 기록).")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--execute", action="store_true", help="실제로 실행(키·상한 조건을 모두 만족할 때만)")
    ap.add_argument("--max-usd", type=parse_cap, default=DEFAULT_MAX_USD, help="예상 비용 상한 (기본 6.0)")
    ap.add_argument("--only", nargs="+", metavar="SET", help=f"일부만: {' '.join(ORDER)}")
    ap.add_argument("--rerun", action="store_true", help="선택한 결과를 다시 평가한다. 기존 파일은 먼저 별도 이름으로 보존해야 한다.")
    args = ap.parse_args(argv)
    selected = select(args.only)
    if args.execute:
        from run_modes import evaluation_lock
        with evaluation_lock(ROOT / "data_private" / "eval", "final-orchestrator"):
            return handle_plan(args, selected)
    return handle_plan(args, selected)


def handle_plan(args, selected) -> int:
    if args.execute:
        from lineage import config
        config.load_env()
    else:
        print("계획: .env는 읽지 않습니다. 현재 프로세스의 설정만 사용합니다.")
    from eval_manifest import corpus_revision
    try:
        revision = corpus_revision()
    except ValueError as error:
        print(f"평가 보류: {error}")
        return 2
    if revision is None:
        print("코퍼스 라벨 없음: 비교·이어하기 전 동일한 자료 스냅샷인지 별도로 확인하세요.")
    else:
        print(f"코퍼스 라벨: {revision} (운영자 지정, DB에서 검증하지 않음)")
    statuses = inspect_results(selected)
    labels = {"current": "현재 조건과 일치", "missing": "결과 없음",
              "stale": "이전 조건의 결과 또는 manifest 없음", "malformed": "손상되었거나 불완전한 결과"}
    for key, status in statuses.items():
        print(f"  {key}: {labels[status]}")
    selected_keys = {s.key for s in selected}
    conflicts = [key for key, status in statuses.items()
                 if status in ("stale", "malformed")
                 or (key in selected_keys and args.rerun and status == "current")]
    steps = [s for s in selected if statuses[s.key] == "missing"]
    print(plan_text(steps, args.max_usd))
    print(prereq_text())
    if conflicts:
        print(f"평가 보류: {', '.join(conflicts)} 결과를 별도 이름으로 보존한 뒤 다시 계획을 확인하세요.")
        return 2 if args.execute else 0
    if not args.execute:
        if "vector" in statuses and "main" not in selected_keys and statuses["main"] != "current":
            print("벡터 비교 보류: 먼저 main 평가 결과가 필요합니다.")
        return 0
    ok, why = decide(steps, args.max_usd, True, has_key())
    print(why)
    if not ok:
        return 0
    prereq = check_prerequisites()
    return prereq or run(steps, args.max_usd)


if __name__ == "__main__":
    sys.exit(main())
