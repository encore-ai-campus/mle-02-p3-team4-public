"""Check whether named artifacts are included in a clean local HEAD checkout."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import subprocess

ROOT = Path(__file__).resolve().parents[1]
CORE = ("README.md", "pyproject.toml", "uv.lock", "demo.py",
        "fixtures/synthetic_graph.json", "scripts/test_portfolio_offline.py")

def git(root, *args, allowed=(0,)):
    result = subprocess.run(
        ["git", "--no-optional-locks", "--literal-pathspecs", *args],
        cwd=root, capture_output=True, env={**os.environ, "GIT_NO_LAZY_FETCH":"1"},
    )
    if result.returncode not in allowed:
        raise RuntimeError("local Git query failed")
    return result

def check(root, paths):
    prefix = git(root, "rev-parse", "--show-prefix").stdout.decode().rstrip("\n")
    head = git(root, "rev-parse", "--verify", "HEAD").stdout.decode().strip()
    rows=[]
    for name in dict.fromkeys(paths):
        p=PurePosixPath(name)
        if (p.is_absolute() or not p.parts or ".." in p.parts or
                name!=p.as_posix() or any(ord(ch)<32 for ch in name)):
            raise ValueError("artifact paths must be normalized project-relative paths")
        entry=git(root,"ls-tree","--full-tree","-z",head,"--",prefix+name).stdout
        committed=bool(entry and entry.split(b" ",2)[1:2]==[b"blob"])
        path=root/name
        if not path.exists() and not path.is_symlink():
            state="missing"
        elif not path.is_file() or path.is_symlink():
            state="not_regular_file"
        else:
            changes=git(root,"status","--porcelain=v1","-z","--no-renames",
                        "--untracked-files=all","--ignored=matching","--",name).stdout
            if changes.startswith(b"!!"):
                state="ignored"
            elif not committed:
                state="untracked" if changes.startswith(b"??") else "not_in_head"
            elif changes:
                state="changed"
            else:
                state="clean_in_head"
        rows.append({"path":name,"state":state})
    return {"scope":"selected_local_git_artifacts_only",
            "head":head,"artifacts":rows,
            "all_selected_in_clean_local_head":bool(rows) and all(r["state"]=="clean_in_head" for r in rows)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths",nargs="*",help="override the default core artifact list")
    args=p.parse_args()
    try:
        result=check(ROOT,args.paths or CORE)
    except (RuntimeError,ValueError,OSError) as e:
        p.exit(2,f"Cannot verify selected artifacts: {e}\n")
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result["all_selected_in_clean_local_head"] else 1

if __name__=="__main__":
    raise SystemExit(main())
