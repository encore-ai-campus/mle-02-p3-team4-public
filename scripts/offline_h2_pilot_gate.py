"""Report whether paired offline evidence justifies considering a paid pilot (no API/DB)."""
import argparse
from collections import Counter
import json
from pathlib import Path

GROUPS = (("dev", 1), ("dev", 2), ("heldout", 1), ("heldout", 2))
METRICS = {"exact_shown_source", "linked_candidate_top5", "linked_candidate_top45"}


def index(rows):
    out = {}
    for row in rows:
        key = row.get("id")
        if not isinstance(key, str) or not key or key in out:
            raise ValueError("missing or duplicate case ID")
        out[key] = row
    return out


def compare(roster, trial):
    if trial.get("metric") not in METRICS:
        raise ValueError("unknown evidence boundary")
    specs, rows = index(roster), index(trial["rows"])
    if set(specs) != set(rows):
        raise ValueError("trial and frozen question IDs differ")
    groups = {group: Counter({"n": 0, "wins": 0, "losses": 0, "unknown": 0,
                              "baseline_hits": 0, "candidate_hits": 0}) for group in GROUPS}
    for key, row in rows.items():
        spec = specs[key]
        group = spec.get("split"), spec.get("hop")
        if type(group[1]) is not int or group not in groups:
            raise ValueError("invalid frozen split or hop")
        stat = groups[group]
        stat["n"] += 1
        a, b = row.get("baseline_hit"), row.get("candidate_hit")
        if any(value is not None and type(value) is not bool for value in (a, b)):
            raise ValueError("expected boolean observation or null")
        if a is None or b is None:
            stat["unknown"] += 1
            continue
        stat["baseline_hits"] += a
        stat["candidate_hits"] += b
        stat["wins"] += b and not a
        stat["losses"] += a and not b
    reasons = []
    if trial["metric"] != "exact_shown_source":
        reasons.append("not_exact_shown_original_evidence")
    if any(not v["n"] or v["unknown"] for v in groups.values()):
        reasons.append("missing_comparable_groups_or_rows")
    if any(groups[split, 1]["losses"] for split in ("dev", "heldout")):
        reasons.append("h1_regression")
    dev, heldout = groups["dev", 2], groups["heldout", 2]
    if dev["wins"] < dev["losses"]:
        reasons.append("development_h2_regression")
    if heldout["wins"] <= heldout["losses"]:
        reasons.append("no_heldout_h2_net_gain")
    return {"metric": trial["metric"], "recommendation": "consider_one_paid_pilot" if not reasons else "hold",
            "reasons": reasons, "groups": {f"{split}_h{hop}": dict(c) for (split, hop), c in groups.items()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("roster", type=Path, help="Frozen before evaluation: array of id/split/hop")
    p.add_argument("trial", type=Path, help="metric, rows with id/baseline_hit/candidate_hit")
    a = p.parse_args()
    try:
        print(json.dumps(compare(json.loads(a.roster.read_text()), json.loads(a.trial.read_text())),
                         ensure_ascii=False, indent=2))
    except (KeyError, TypeError, ValueError) as exc:
        p.exit(2, f"Invalid offline comparison: {exc}\n")


if __name__ == "__main__":
    main()
