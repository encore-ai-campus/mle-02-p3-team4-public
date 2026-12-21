"""User-facing graph questions, separate from frozen historic evaluations."""
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
USER_QUESTIONS = ROOT / "data" / "graph_user_questions_v2.json"
PID = r"[0-9]{4}\.[0-9]{4,5}"
EDGE = re.compile(rf"^E:({PID})>({PID})$")
FAMILIES = {"citation_chain", "shared_citer", "shared_reference", "cross_paper_evidence"}


def load_user_questions(path=USER_QUESTIONS):
    """No fallback to outdated scoring questions; only reviewed user-facing rows."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
        if doc["schema"] != 2:
            return []
        rows, seen_id, seen_question = [], set(), set()
        for row in doc["questions"]:
            qid, question, family = row["id"], row["question"], row["family"]
            text = " ".join(question.split())
            if (not re.fullmatch(r"GQ2-\d{2}", qid) or qid in seen_id or not text
                    or len(text) > 400 or text in seen_question or family not in FAMILIES
                    or row.get("status") != "local_path_verified"):
                return []
            seen_id.add(qid)
            seen_question.add(text)
            rows.append({"id":qid, "question":text, "family":family})
        return rows
    except (AttributeError, OSError, ValueError, TypeError, KeyError):
        return []
