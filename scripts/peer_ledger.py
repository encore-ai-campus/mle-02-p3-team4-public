"""Read-only, stdlib-only audit of stored Paper Lineage evaluation JSON."""
import argparse, hashlib, json, math, re
from pathlib import Path
def audit(raw, gold_raw):
    doc=json.loads(raw)
    gold=json.loads(gold_raw)
    if isinstance(gold,list):
        contracts={}
        for row in gold:
            key=row["id"]
            if not isinstance(key,str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,80}",key) or key in contracts:
                raise ValueError("invalid or duplicate contract ID")
            contract={}
            if row.get("expected_status") is not None: contract["status"]=row["expected_status"]
            for field in ("route", "fallback"):
                if row.get("expected_"+field) is not None: contract[field]=row["expected_"+field]
            reasons={row[k] for k in ("expected_reason","expected_withheld_reason","expected_blocked_reason") if row.get(k) is not None}
            if len(reasons)>1: raise ValueError("conflicting expected reasons")
            if reasons: contract["reason_code"]=reasons.pop()
            contracts[key]=contract
        gold=contracts
    if not isinstance(gold,dict): raise ValueError("expected ID-to-contract map")
    for k,v in gold.items():
        if not isinstance(v,dict) or set(v)-{"status","reason_code","route","fallback"} or not all(type(x) is bool if field=="fallback" else isinstance(x,str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,80}",x) for field,x in v.items()): raise ValueError("invalid contract")
    def cmp(a,b):
        return None if a is None or b is None else a==b
    def status_compare(actual, expected):
        if actual is None or expected is None:
            return None
        actual, expected = actual.casefold(), expected.casefold()
        if expected == "withheld":
            return actual in {"withheld", "held", "out_of_scope"}
        return actual == expected
    def safe(x):
        return x if isinstance(x,str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,80}",x) else None
    def num(x,integer):
        return x if type(x) in ((int,) if integer else (int,float)) and x>=0 and math.isfinite(x) else None
    rows=[]
    for i,run in enumerate(doc["runs"],1):
        seen=set()
        for obs in run["rows"]:
            key=safe(obs["id"])
            if not key or key in seen: raise ValueError("missing, duplicate, or invalid case ID")
            seen.add(key)
            contract=gold.get(key,{})
            status=safe(obs.get("status"))
            reasons={x for k in ("reason_code","blocked_reason","withheld_reason") if (x:=safe(obs.get(k))) is not None}
            reason_conflict=len(reasons)>1
            reason=next(iter(reasons)) if len(reasons)==1 else None
            expected=safe(contract.get("status")); expected_reason=safe(contract.get("reason_code"))
            ms=num(obs.get("elapsed_ms"),False)
            sec=num(obs.get("seconds"),False)
            telemetry={k:num(obs.get(k),True) for k in ("prompt_tokens","completion_tokens","embedding_calls","embedding_tokens")}
            checks={k:obs[k] if type(obs.get(k)) is bool else None for k in ("gold_retrieved","gold_cited","verified")}
            shown=obs.get("shown_evidence_ids")
            route=safe(obs.get("route")); expected_route=contract.get("route")
            fallback=obs.get("fallback")
            if type(fallback) is not bool: fallback=None
            expected_fallback=contract.get("fallback")
            rows.append(dict(**telemetry,**checks,shown_count=len(shown) if isinstance(shown,list) else None,run=i,id=key,route=route,expected_route=expected_route,route_match=cmp(route,expected_route),fallback=fallback,expected_fallback=expected_fallback,fallback_match=cmp(fallback,expected_fallback),status=status,expected_status=expected,status_match=status_compare(status,expected),reason_code=reason,reason_conflict=reason_conflict,expected_reason_code=expected_reason,reason_match=cmp(reason,expected_reason),elapsed_ms=ms if ms is not None else sec*1000 if sec is not None else None,calls=num(obs.get("calls"),True)))
    return dict(kind="stored_result_audit_not_live",result_sha256=hashlib.sha256(raw).hexdigest(),contract_sha256=hashlib.sha256(gold_raw).hexdigest(),rows=rows,unobserved_contract_ids=sorted(set(gold)-{r["id"] for r in rows}))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("result",type=Path);p.add_argument("contracts",type=Path)
    a=p.parse_args(); print(json.dumps(audit(a.result.read_bytes(),a.contracts.read_bytes()),ensure_ascii=False,indent=2))
