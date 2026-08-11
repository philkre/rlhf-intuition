"""Disk accounting and checkpoint retention for run outputs.

Checkpoints are ~540 MB each at 135M parameters in fp32. A single reward-model
sweep writes seven of them and a KL sweep writes five more, so run directories
grow past 10 GB without anyone deciding they should. The spec says to keep
final and best only; this module is that policy in code rather than prose.
"""

import shutil
from pathlib import Path

# A directory is only treated as a checkpoint if it contains one of these.
# Without this guard, prune_checkpoints would happily delete logs, plots, or
# anything else that happened to sit under the run root.
_CHECKPOINT_MARKERS = ("config.json", "model.safetensors", "pytorch_model.bin")

DEFAULT_KEEP = ("final", "best")


def directory_size(path: Path | str) -> int:
    """Total bytes of every file under `path`, following no symlinks."""
    path = Path(path)
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file() and not f.is_symlink())


def human_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024 or unit == "TB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024
    return f"{value:.1f} TB"


def is_checkpoint(path: Path) -> bool:
    return path.is_dir() and any((path / marker).exists() for marker in _CHECKPOINT_MARKERS)


def find_checkpoints(root: Path | str) -> list[Path]:
    """Every checkpoint directory under `root`, sorted by path."""
    root = Path(root)
    if not root.exists():
        return []
    found = [p for p in root.rglob("*") if is_checkpoint(p)]
    if is_checkpoint(root):
        found.append(root)
    return sorted(found)


def prune_checkpoints(
    root: Path | str,
    keep: tuple[str, ...] = DEFAULT_KEEP,
    dry_run: bool = True,
) -> list[tuple[Path, int]]:
    """Delete checkpoints under `root` whose directory name is not in `keep`.

    Returns the (path, bytes) pairs removed, or that would be removed when
    `dry_run` is True — which is the default, because this deletes model
    weights that can cost hours to reproduce. Pass `dry_run=False` explicitly.

    Only directories carrying a checkpoint marker file are ever considered, so
    logs, configs and plots under the same root are untouched.
    """
    root = Path(root).resolve()
    removed: list[tuple[Path, int]] = []

    for checkpoint in find_checkpoints(root):
        if checkpoint.name in keep:
            continue
        # Belt and braces: never step outside the root we were handed.
        if root not in checkpoint.resolve().parents and checkpoint.resolve() != root:
            continue
        size = directory_size(checkpoint)
        removed.append((checkpoint, size))
        if not dry_run:
            shutil.rmtree(checkpoint)

    return removed


def report(root: Path | str) -> str:
    """One-line-per-checkpoint summary, for eyeballing between phases."""
    checkpoints = find_checkpoints(root)
    if not checkpoints:
        return f"{root}: no checkpoints"
    lines = [
        f"  {human_bytes(directory_size(c)):>10}  {c.relative_to(Path(root))}"
        for c in checkpoints
    ]
    total = sum(directory_size(c) for c in checkpoints)
    lines.append(f"  {human_bytes(total):>10}  TOTAL across {len(checkpoints)} checkpoints")
    return "\n".join(lines)
