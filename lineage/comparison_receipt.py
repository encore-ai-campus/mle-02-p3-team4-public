"""Allow-listed actual comparison execution events, without prompts or connection details."""
from contextlib import contextmanager
from contextvars import ContextVar

LIVE = ContextVar("comparison_receipt", default=None)
EVENTS = {
    "route": {"hybrid", "graph", "vector"},
    "body_query": {"original", "translated", "original_after_failure", "not_used"},
    "step": {"graph_lookup", "body_scoped", "body_global", "body_lexical", "vector_lookup",
             "supervisor_route_override", "planner_entered", "planner_expanded"},
    "ranking": {"vector", "structural", "rrf", "rrf_rerank", "rrf_after_failure"},
}

@contextmanager
def capture(arm, corpus_revision=None):
    if arm not in {"hybrid", "vector"}:
        raise ValueError("unexpected comparison arm")
    # corpus_revision is validated by eval_manifest before an actual run. Not a DB attestation.
    state = {"arm": arm, "corpus_revision": corpus_revision,
             "comparison": "vector_only_vs_full_hybrid", "events": {}}
    token = LIVE.set(state)
    try:
        yield state
    finally:
        LIVE.reset(token)


def mark(field, value):
    state = LIVE.get()
    if state is not None and value in EVENTS.get(field, ()):
        bucket = state["events"].setdefault(field, [])
        if value not in bucket:
            bucket.append(value)
