"""Read-only vector schema checks shared by builder and preflight."""

LABELS = {"ctx_embedding": "CitationContext", "paper_embedding": "Paper", "chunk_embedding": "Chunk"}
TARGETS = {
    "CitationContext": "MATCH (n:CitationContext {project:$t})-[:FROM]->(:Paper {project:$t}), (n)-[:ABOUT]->(:Paper {project:$t})",
    "Paper": "MATCH (n:Paper {project:$t})",
}
SHOW = "SHOW INDEXES YIELD name, state, type, entityType, labelsOrTypes, properties, options"


def status(rows, name, dim, *, require_online=True):
    matching = [r for r in rows if r.get("name") == name]
    if not matching:
        return "없음"
    if len(matching) != 1:
        return "중복"
    row = matching[0]
    options = row.get("options")
    indexes = options.get("indexConfig") if isinstance(options, dict) else None
    dims = indexes.get("vector.dimensions") if isinstance(indexes, dict) else None
    sim = indexes.get("vector.similarity_function") if isinstance(indexes, dict) else None
    if (row.get("type") != "VECTOR" or row.get("entityType") != "NODE"
            or row.get("labelsOrTypes") != [LABELS[name]] or row.get("properties") != ["embedding"]
            or type(dims) is not int or dims != dim or not isinstance(sim, str) or sim.lower() != "cosine"):
        return "스키마 불일치"
    state = row.get("state")
    if state == "ONLINE" or (not require_online and state == "POPULATING"):
        return "정상"
    return "온라인 아님"
