"""논문 본문 PDF를 받는다. 결과는 data_private/fulltext/ (커밋 안 함, 재배포 금지).

- arXiv 논문: export.arxiv.org에서 3초에 1건 (arXiv 요청 속도 제한).
- 그 밖: OpenAlex가 알려 주는 공개(OA) PDF 중 아래 학술 사이트의 것만. 없으면 초록만 쓴다.
받는 범위는 src/lineage/config.py의 BODY_SCOPE이며 비어 있으면 받지 않는다. 이미 받은 파일은 건너뛴다. 연속으로 막히면(403·429) 멈춘다.

실행: python scripts/fetch_fulltext.py
"""
import json                                                                                                     # OpenAlex 응답·받기 기록
import logging                                                                                                  # 진행 로그
import re                                                                                                       # arXiv ID 확인
import sys                                                                                                      # 프로젝트 경로 추가
import time                                                                                                     # 요청 간격
import urllib.error                                                                                             # HTTP 오류 구분
import urllib.parse                                                                                             # 주소 조립·호스트 확인
import urllib.request                                                                                           # PDF 요청
from pathlib import Path                                                                                        # 저장 경로

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lineage.scope import load_body_scope                                                                       # noqa: E402 - 본문 범위 읽기

OUT = ROOT / "data_private" / "fulltext"                                                                        # 원문 저장 폴더 (Git 제외)
ARXIV_ID = re.compile(r"\d{4}\.\d{4,5}|[a-z\-]+/\d{7}")                                                         # arXiv ID 모양
HOSTS = ("arxiv.org", "aclanthology.org", "openreview.net", "proceedings.neurips.cc", "papers.nips.cc",         # PDF를 받는 학술 사이트
         "proceedings.mlr.press", "ojs.aaai.org")
DELAY = 3.0                                                                                                     # arXiv 요청 간격(초)
MAX_BYTES = 40 * 1024 * 1024                                                                                    # PDF 크기 상한
logger = logging.getLogger(__name__)


# ==============================================================
# URL 내용을 읽음 (크기 상한 + 1바이트까지)
# 입력: url / 반환: bytes
# ==============================================================
def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "paper-lineage-study/1.0"})                        # 개인정보 없는 일반 User-Agent
    with urllib.request.urlopen(req, timeout=90) as r:
        return r.read(MAX_BYTES + 1)


# ==============================================================
# 논문 PDF의 저장 위치
# 입력: pid / 반환: Path
# ==============================================================
def file_of(pid: str) -> Path:
    return OUT / "pdf" / (pid.replace("/", "_") + ".pdf")


# ==============================================================
# arXiv가 아닌 논문의 공개 PDF 주소 조회
# 입력: OpenAlex work ID / 반환: 주소, 없으면 None
# ==============================================================
def open_pdf_url(work: str) -> str | None:
    """arXiv가 아닌 논문의 공개 PDF 주소."""
    d = json.loads(get(f"https://api.openalex.org/works/{urllib.parse.quote(work)}?select=locations"))
    for loc in d.get("locations") or []:
        url = loc.get("pdf_url")
        host = urllib.parse.urlparse(url or "").hostname or ""
        if url and url.startswith("https://") and any(host == h or host.endswith("." + h) for h in HOSTS):      # https이고 허용한 사이트만
            return url
    return None


# ==============================================================
# 범위의 논문 PDF를 받고 결과를 download_log.json에 기록
# 입력: 없음 / 반환: 없음
# ==============================================================
def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    pids = load_body_scope()
    if not pids:
        raise SystemExit("BODY_SCOPE가 비어 있습니다. 범위를 정한 뒤 실행하세요.")
    (OUT / "pdf").mkdir(parents=True, exist_ok=True)
    log, blocked = {}, 0                                                                                        # 논문별 결과, 연속 차단 횟수
    for n, pid in enumerate(pids, 1):
        path = file_of(pid)
        if path.exists():                                                                                       # 받은 파일은 다시 받지 않음
            log[pid] = "ok"
            continue
        try:
            url = f"https://export.arxiv.org/pdf/{pid}" if ARXIV_ID.fullmatch(pid) else open_pdf_url(pid)
            if not url:
                log[pid] = "no_open_pdf"
                time.sleep(0.2)
                continue
            data = get(url)
            if data[:5] != b"%PDF-" or len(data) > MAX_BYTES:                                                   # PDF가 아니거나 너무 크면 저장 안 함
                log[pid] = "not_pdf_or_too_big"
            else:
                path.write_bytes(data)
                log[pid] = "ok"
            blocked = 0
        except urllib.error.HTTPError as e:                                                                     # HTTP 상태를 기록
            log[pid] = f"http_{e.code}"
            blocked = blocked + 1 if e.code in (403, 429) else 0
            if blocked >= 5:                                                                                    # 계속 막히면 중단
                logger.warning("연속 차단 5회: 멈춥니다")
                break
            time.sleep(30 if blocked else 0)
        except (OSError, ValueError) as e:
            log[pid] = type(e).__name__
        time.sleep(DELAY)
        if n % 50 == 0:
            logger.info("%d/%d 받음 %d", n, len(pids), sum(v == "ok" for v in log.values()))
    (OUT / "download_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    counts = {}
    for v in log.values():
        counts[v] = counts.get(v, 0) + 1
    logger.info("결과: %s | 대상 %d", counts, len(pids))


if __name__ == "__main__":
    main()
