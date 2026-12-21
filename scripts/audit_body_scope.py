"""Compare body-gold source coverage without a model, network, or database."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import unicodedata

ROOT = Path(__file__).resolve().parents[1]

def core_scope(config):
    matches = [ast.literal_eval(node.value) for node in ast.parse(config).body
               if isinstance(node, ast.Assign) and any(
                   isinstance(t, ast.Name) and t.id == "BODY_SCOPE" for t in node.targets)]
    if len(matches) != 1 or not isinstance(matches[0], (tuple, list)):
        raise ValueError("expected one literal BODY_SCOPE")
    return set(matches[0])

def normalize(text):
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()

def audit(raw_chunks, manifest, questions, core):
    meta = manifest["files"]["chunks.jsonl"]
    if hashlib.sha256(raw_chunks).hexdigest() != meta["sha256"]:
        raise ValueError("chunk export hash mismatch")
    indexed = {}
    for line in raw_chunks.splitlines():
        row = json.loads(line)
        key = row["chunk_id"]
        if key in indexed or key != f"{row['pid']}#p{row['page']}#c{row['chunk_no']}":
            raise ValueError("duplicate or malformed chunk identity")
        indexed[key] = row
    if len(indexed) != meta["rows"]:
        raise ValueError("chunk export count mismatch")
    pools={"core":core,"export":{r["pid"] for r in indexed.values()}}
    rows=[]
    for label, scope in pools.items():
        for q in questions:
            if q["chunk_policy"] != manifest["policy"]:
                raise ValueError("gold/export policy mismatch")
            e=q["evidence"]
            quote=normalize(e["quote"])
            if not quote:
                raise ValueError("empty source anchor")
            matches=[indexed[c] for c in e["chunk_ids"] if c in indexed and
                     indexed[c]["pid"] in scope and indexed[c]["pid"] == e["pid"] and
                     indexed[c]["page"] == e["page"]]
            rows.append({"scope":label,"id":q["id"],"in_scope":e["pid"] in scope,
                         "page_linked":bool(matches),
                         "quote_linked":any(quote in normalize(r["text"]) for r in matches)})
    return {"kind":"frozen_corpus_anchor_audit_not_retrieval","papers":{k:len(v) for k,v in pools.items()},
            "rows":rows,"totals":{k:{field:sum(row[field] for row in rows if row["scope"]==k)
             for field in ("in_scope","page_linked","quote_linked")} for k in pools}}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot",type=Path)
    a=p.parse_args()
    result=audit((a.snapshot/"chunks.jsonl").read_bytes(),
                 json.loads((a.snapshot/"manifest.json").read_bytes()),
                 json.loads((ROOT/"data/body_eval_v1.json").read_bytes()),
                 core_scope((ROOT/"src/lineage/config.py").read_text()))
    print(json.dumps(result,indent=2))

if __name__ == "__main__":
    main()
