from pathlib import Path

from rlhf_intuition.storage import (
    directory_size,
    find_checkpoints,
    human_bytes,
    is_checkpoint,
    prune_checkpoints,
    report,
)


def _checkpoint(root: Path, name: str, size: int = 32) -> Path:
    path = root / name
    path.mkdir(parents=True)
    (path / "config.json").write_text("{}")
    (path / "model.safetensors").write_bytes(b"x" * size)
    return path


def test_recognises_a_checkpoint_by_its_marker_files(tmp_path):
    assert is_checkpoint(_checkpoint(tmp_path, "final"))


def test_plain_directory_is_not_a_checkpoint(tmp_path):
    plain = tmp_path / "logs"
    plain.mkdir()
    (plain / "train.log").write_text("step 1")
    assert not is_checkpoint(plain)


def test_finds_every_checkpoint_under_root(tmp_path):
    _checkpoint(tmp_path, "final")
    _checkpoint(tmp_path, "step_100")
    (tmp_path / "logs").mkdir()
    assert {p.name for p in find_checkpoints(tmp_path)} == {"final", "step_100"}


def test_directory_size_sums_files(tmp_path):
    path = _checkpoint(tmp_path, "final", size=100)
    assert directory_size(path) == 102  # 100 bytes of weights + "{}"


def test_missing_directory_has_zero_size(tmp_path):
    assert directory_size(tmp_path / "nope") == 0


def test_prune_is_dry_run_by_default(tmp_path):
    _checkpoint(tmp_path, "final")
    doomed = _checkpoint(tmp_path, "step_100")
    removed = prune_checkpoints(tmp_path)
    assert [p.name for p, _ in removed] == ["step_100"]
    assert doomed.exists(), "dry run must not delete anything"


def test_prune_deletes_only_when_asked(tmp_path):
    kept = _checkpoint(tmp_path, "final")
    doomed = _checkpoint(tmp_path, "step_100")
    prune_checkpoints(tmp_path, dry_run=False)
    assert kept.exists()
    assert not doomed.exists()


def test_prune_keeps_final_and_best(tmp_path):
    _checkpoint(tmp_path, "final")
    _checkpoint(tmp_path, "best")
    _checkpoint(tmp_path, "step_5")
    prune_checkpoints(tmp_path, dry_run=False)
    assert {p.name for p in find_checkpoints(tmp_path)} == {"final", "best"}


def test_prune_never_touches_non_checkpoint_directories(tmp_path):
    _checkpoint(tmp_path, "step_1")
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "train.log").write_text("step 1")
    plots = tmp_path / "plots"
    plots.mkdir()
    (plots / "kl.png").write_bytes(b"png")

    prune_checkpoints(tmp_path, dry_run=False)

    assert logs.exists() and (logs / "train.log").exists()
    assert plots.exists() and (plots / "kl.png").exists()


def test_custom_keep_set(tmp_path):
    _checkpoint(tmp_path, "final")
    _checkpoint(tmp_path, "kl_0.02")
    prune_checkpoints(tmp_path, keep=("kl_0.02",), dry_run=False)
    assert {p.name for p in find_checkpoints(tmp_path)} == {"kl_0.02"}


def test_prune_on_empty_root_is_a_no_op(tmp_path):
    assert prune_checkpoints(tmp_path) == []


def test_human_bytes_scales():
    assert human_bytes(512) == "512 B"
    assert human_bytes(2048) == "2.0 KB"
    assert human_bytes(540 * 1024 * 1024) == "540.0 MB"


def test_report_lists_checkpoints_and_a_total(tmp_path):
    _checkpoint(tmp_path, "final")
    _checkpoint(tmp_path, "best")
    text = report(tmp_path)
    assert "final" in text and "best" in text
    assert "TOTAL across 2 checkpoints" in text


def test_report_handles_no_checkpoints(tmp_path):
    assert "no checkpoints" in report(tmp_path)
