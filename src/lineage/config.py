"""모델, 검색 범위, 순위 결합, 파일 경로 설정. 비밀값은 .env에만 둔다."""

import os
from pathlib import Path

import certifi

ROOT = Path(__file__).resolve().parents[2]                  # paper-lineage-graphrag/
PROJECT_TAG = "paper_lineage"                               # Neo4j 노드의 project 속성
CHAT_MODEL = "gpt-6-luna"                                   # 추론·검증 (OPENAI_CHAT_MODEL로 바꿀 수 있음)
EMBEDDING_MODEL = "text-embedding-3-small"                  # 저장 벡터와 같은 임베딩 모델
EMBEDDING_DIMENSION = 1536                                  # 저장 벡터의 차원
PRICE_PER_MILLION = {"gpt-6-luna": (0.10, 0.50)}          # 입력·출력 100만 토큰당 달러 (OpenAI 모델 문서, 2026-12-24 확인)
RERANK_MODEL = CHAT_MODEL                                   # 근거 재순위화
VECTOR_CTX_K = 8                                            # 인용 문장 벡터 검색 개수
VECTOR_PAPER_K = 5                                          # 논문 벡터 검색 개수
BODY = "on"                 # 본문 청크 근거. LINEAGE_BODY=off 로 끄고 비교
BODY_SEARCH = "hybrid"      # hybrid(벡터+단어 RRF) | vector | word. LINEAGE_BODY_SEARCH로 바꿔 비교
BODY_POOL = 2500             # 검색 범위를 좁히기 전에 단어 검색에서 받는 개수
BODY_LANG = "en"            # ko: 한글 질문은 한글 번역 조각(KoChunk)을 한글 그대로 찾는다. LINEAGE_BODY_LANG=ko (KoChunk 색인이 있는 DB만)
BODY_ANSWER_KO = "on"      # 완전한 쪽 번역이 있으면 답변·검증에 사용
BODY_TRANSLATE = "on"       # 한국어 질문은 영어로 옮겨 본문을 찾는다 (LLM·임베딩 1회씩). LINEAGE_BODY_TRANSLATE=off 로 끄고 비교
HOP2_TRANSLATE = "on"       # LINEAGE_HOP2_TRANSLATE=off 로 두 번째 인용의 BM25 번역 확장을 끈다
# 본문 검색 기본 범위: 검증된 RAG 시드 33편. 1단계 결과 재현용 6편은 별도 보관.
BODY_STAGE1_SCOPE = ("2210.03629", "2210.03350", "2212.10509",
                     "2305.06983", "2310.11511", "2401.15884")
BODY_SCOPE = (
    "1706.03762", "1810.04805", "2005.14165", "2005.11401", "2002.08909",
    "2004.04906", "2007.01282", "2004.12832", "2112.04426", "2208.03299",
    "2301.12652", "2302.00083", "2310.11511", "2305.06983", "2401.15884",
    "2212.10496", "2404.16130", "2309.15217", "2307.03172", "2210.03629",
    "2302.04761", "2201.11903", "2203.02155", "2302.13971", "2307.09288",
    "2312.10997", "2202.03629", "1809.09600", "2009.02252", "2112.09118",
    "2212.10509", "2405.14831", "2210.03350",
)
CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK = 1200, 200, 200       # 청크 글자 수, 겹침, 버리는 길이
CHUNK_POLICY_KEY = "page-1200-200-noappx-v4"             # 청크 기준의 이름. 기준을 바꾸면 함께 바꾼다 (v4 = v3 + 확정 제외 목록)
EXCLUDED_CHUNKS_PATH = ROOT / "data" / "excluded_chunks.json"  # 청킹 뒤에 뺄 청크 ID (목차·숫자 나열). 번호는 바꾸지 않는다
BODY_TOP_K, BODY_LINKED_K, BODY_FOLLOW_K = 6, 4, 4          # 본문 청크: 전체 / 이름 나온 논문 안 / 그 후속 논문 안
BODY_CITED_K = 4            # 본문 청크: 이름 나온 논문이 인용한 앞 논문, 계획 에이전트의 중간 논문 안
BODY_SLOTS = 10             # EVIDENCE_LIMIT 가운데 본문 청크 몫. 인용 관계가 많아도 원문이 밀려나지 않게 한다
EVIDENCE_LIMIT = 45
BETWEEN_PATHS = 6          # 양 끝을 아는 질문에서 가져오는 두 단계 경로 수 (경로마다 인용 2건)
BRIDGE_LIMIT = 15          # 계획 에이전트가 중간 논문에서 더 가져오는 인용 수
PLANNER = "on"             # LINEAGE_PLANNER=off 로 끄고 비교                                         # 추론기에 넘기는 근거 상한
CONFLICT_CHECK = "on"                               # 검증에서 근거끼리의 모순도 판정. LINEAGE_CONFLICT_CHECK=off 로 끈다
VERIFY_ALL = "on"                                   # 판정이 빠진 주장은 통과시키지 않는다. off 는 비교 실험용
RERANK_CANDIDATES = 60                                      # LLM 재순위화에 넘기는 후보 수
RRF_C = 60                                                  # 역순위 결합 보정 상수
BM25_K1, BM25_B = 1.5, 0.75
RANKING = "rrf_rerank"                                      # structural | rrf | rrf_rerank (LINEAGE_RANKING으로 바꿈)
MIN_VECTOR_SCORE = 0.45                                     # 이름 연결이 없고 벡터 최고점이 낮으면 범위 밖
MAX_REASON_ATTEMPTS = 2                                     # 검증 실패 시 다시 추론하는 횟수 포함
RECURSION_LIMIT = 30                                        # 그래프 무한 반복 방지
QUERY_LOG_PATH = ROOT / "logs" / "paper_lineage" / "query.log"


# ==============================================================
# 프로젝트 .env를 읽는다. 이미 있는 환경변수와 파일에서 먼저 나온 값이 우선한다.
# python-dotenv는 같은 키가 두 번 있으면 뒤의 값을 쓰므로 직접 읽는다.
# 입력: 없음 / 반환: 없음
# ==============================================================
def load_env() -> None:
    if os.environ.get("LINEAGE_NO_DOTENV") == "1":          # 로컬 화면: 셸에서 준 값만 쓰고 .env를 읽지 않는다
        os.environ.setdefault("SSL_CERT_FILE", certifi.where())
        return
    for path in (ROOT / ".env", ROOT.parent / ".env"):
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    # Aura에서 내려받는 접속 파일은 사용자 이름을 NEO4J_USERNAME으로 적는다
    if os.environ.get("NEO4J_USERNAME"):
        os.environ.setdefault("NEO4J_USER", os.environ["NEO4J_USERNAME"])
    # neo4j+s:// 인증서 검증용. 일부 Python의 기본 인증서 목록에는 Aura의 루트 인증서가 없다
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())


# ==============================================================
# 환경변수가 있으면 그 값, 없으면 기본값.
# 입력: 환경변수 이름, 기본값 / 반환: 설정 문자열
# ==============================================================
def setting(name: str, default: str) -> str:
    return os.environ.get(name) or default
