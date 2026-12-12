import subprocess
import sys
import pytest
from aica_orch.kernel.enforce import PermitEnforcer
from aica_orch.kernel.policy import PolicyEngine
from aica_orch.runtime.sandbox import LocalGuardedRunner
from aica_orch.security.exec_audit import ExecAudit
from aica_orch.security.path_guard import PathGuard, PathNotAllowed


@pytest.fixture
def runner(tmp_path, authority):
    guard = PathGuard([tmp_path])
    audit = ExecAudit(tmp_path / "audit.jsonl")
    policy = PolicyEngine(("exec.command", "file.write", "file.move", "file.delete"), guard)
    return LocalGuardedRunner(PermitEnforcer(authority, policy, audit), guard, audit)


def test_shell_false_and_real_command(runner, tmp_path, monkeypatch):
    original = subprocess.run
    captured = []
    def checked(args, **kwargs):
        captured.append(kwargs)
        assert isinstance(args, list) and kwargs["shell"] is False
        return original(args, **kwargs)
    monkeypatch.setattr(subprocess, "run", checked)
    result = runner.run([sys.executable, "-c", "print('guarded')"], cwd=tmp_path)
    assert result.returncode == 0 and result.stdout.strip() == "guarded"
    assert len(captured) == 1
    with pytest.raises(TypeError):
        runner.run("echo unsafe", cwd=tmp_path)
    with pytest.raises(PathNotAllowed):
        runner.run([sys.executable, "--version"], cwd=tmp_path.parent)


def test_file_helpers_and_audit_failure(runner, tmp_path, monkeypatch):
    origin = runner.write_file(tmp_path / "file", "content")
    moved = runner.move_file(origin, tmp_path / "moved")
    assert moved.read_text() == "content"
    runner.delete_file(moved)
    assert not moved.exists()
    monkeypatch.setattr(runner.audit, "record", lambda **kwargs: False)
    with pytest.raises(PermissionError, match="audit"):
        runner.write_file(tmp_path / "never-created", "blocked")
    assert not (tmp_path / "never-created").exists()
    with pytest.raises(PermissionError):
        runner.run([sys.executable, "--version"], cwd=tmp_path)
