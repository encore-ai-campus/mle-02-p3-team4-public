"""소스 위생: 모든 .py 가 문법 오류 없이 컴파일되고, 비밀값처럼 보이는 문자열이 코드·문서에 없다 (읽기만, 실행하지 않음)."""
import ast
import re
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SECRET = re.compile(r"sk-[A-Za-z0-9_\-]{20,}|neo4j\+s://[^\s'\"]*:[^\s'\"@]+@|postgres(?:ql)?://[^\s'\"]*:[^\s'\"@]+@|pk-lf-[0-9a-f\-]{16,}|sk-lf-[0-9a-f\-]{16,}")


def tracked(*suffixes):
    try:
        out = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):
        return []                                                                    # git 저장소가 아니면 건너뜀
    return [ROOT / f for f in out if f.endswith(suffixes) and not f.startswith("archive/") and (ROOT / f).exists()]


class SourceHygieneTest(unittest.TestCase):
    def test_every_python_file_parses(self):
        files = tracked(".py")
        if not files:
            self.skipTest("git 저장소가 아님")
        for path in files:
            with self.subTest(file=path.name):
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_no_unused_imports(self):
        files = tracked(".py")
        if not files:
            self.skipTest("git 저장소가 아님")
        unused = []
        for path in files:
            src = path.read_text(encoding="utf-8")
            tree, lines = ast.parse(src), src.splitlines()
            used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)) and "noqa" not in lines[node.lineno - 1]:
                    if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                        continue
                    for alias in node.names:
                        name = (alias.asname or alias.name).split(".")[0]
                        if name != "*" and name not in used and "__all__" not in src:
                            unused.append(f"{path.relative_to(ROOT)}:{node.lineno} {name}")
        self.assertEqual(unused, [], "쓰지 않는 import")

    def test_no_secret_like_strings_in_tracked_text(self):
        files = tracked(".py", ".md", ".json", ".csv", ".toml", ".txt", ".yml", ".yaml", ".example")
        if not files:
            self.skipTest("git 저장소가 아님")
        hits = []
        for path in files:
            rel = path.relative_to(ROOT).as_posix()
            if path.stat().st_size > 5_000_000 or rel.startswith("tests/"):      # 테스트의 가짜 값은 제외(보안 검사 입력 예시)
                continue
            text = path.read_text(encoding="utf-8", errors="ignore")
            hits += [rel for m in SECRET.finditer(text) if "EXAMPLE" not in m.group(0)]       # 보안 검사 예시 문항의 가짜 키(EXAMPLE)는 허용
        self.assertEqual(hits, [], "비밀값처럼 보이는 문자열이 저장소에 있다")

    def test_env_file_is_not_tracked(self):
        names = {p.name for p in tracked("")}
        self.assertNotIn(".env", names)


if __name__ == "__main__":
    unittest.main()
