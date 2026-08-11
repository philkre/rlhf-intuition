import ast
import subprocess
import sys
from pathlib import Path

import rlhf_intuition.mos as mos_pkg

FORBIDDEN = {"torch", "transformers", "trl", "datasets", "numpy", "sentence_transformers"}
MOS_DIR = Path(mos_pkg.__file__).parent


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names.add(node.module.split(".")[0])
    return names


def test_mos_package_imports_no_ml_libraries():
    for path in MOS_DIR.rglob("*.py"):
        offenders = _imported_modules(path) & FORBIDDEN
        assert not offenders, f"{path} imports {offenders}"


def test_importing_mos_pulls_in_no_ml_libraries():
    # Must be a subprocess: the rest of the suite loads torch, so checking
    # sys.modules in-process would report other tests' imports, not ours.
    code = (
        "import sys; import rlhf_intuition.mos.checker;"
        f"leaked = {sorted(FORBIDDEN)!r};"
        "found = [m for m in leaked if m in sys.modules];"
        "print(','.join(found))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "", f"mos pulled in {result.stdout.strip()}"
