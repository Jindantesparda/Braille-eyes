"""One-off hygiene check: compile everything and report unused imports.

Not part of the test suite; a development aid run manually while building.  Kept
out of ``tests/`` so it never runs as part of the suite.
"""

from __future__ import annotations

import ast
import pathlib
import sys


def unused_imports(path: pathlib.Path):
    src = path.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return [("syntax error", str(exc))]

    imported = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported[alias.asname or alias.name.split(".")[0]] = node.lineno
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name != "*":
                    imported[alias.asname or alias.name] = node.lineno

    used = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            used.add(node.id)
        elif isinstance(node, ast.Attribute):
            base = node
            while isinstance(base, ast.Attribute):
                base = base.value
            if isinstance(base, ast.Name):
                used.add(base.id)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            # Names mentioned in docstrings or annotations still count as "used"
            # for this heuristic's purposes.
            for token in node.value.replace(",", " ").replace(".", " ").split():
                used.add(token.strip("'\"()[]:"))

    return sorted(
        (line, name) for name, line in imported.items() if name not in used
    )


def main() -> int:
    roots = [pathlib.Path("soundvision"), pathlib.Path("tools"),
             pathlib.Path("tests"), pathlib.Path("run.py")]
    total = 0
    for root in roots:
        paths = [root] if root.is_file() else sorted(root.rglob("*.py"))
        for path in paths:
            if "__pycache__" in str(path):
                continue
            bad = unused_imports(path)
            if bad:
                total += len(bad)
                print(f"{path}:")
                for line, name in bad:
                    print(f"    line {line}: {name}")
    print(f"\n{total} potentially unused imports")
    return 0


if __name__ == "__main__":
    sys.exit(main())
