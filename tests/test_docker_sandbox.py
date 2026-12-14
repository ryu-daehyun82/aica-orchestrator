import errno
from pathlib import Path
import subprocess
from unittest.mock import Mock

import pytest

from aica_orch.kernel.enforce import NotPermitted, PermitEnforcer
from aica_orch.kernel.policy import PolicyEngine
from aica_orch.runtime import DockerSandboxConfig, DockerSandboxRunner, SandboxUnavailableError
from aica_orch.security.exec_audit import ExecAudit
from aica_orch.security.path_guard import PathGuard, PathNotAllowed


@pytest.fixture
def runner(tmp_path, authority):
    guard = PathGuard([tmp_path])
    audit = ExecAudit(tmp_path / "audit.jsonl")
    return DockerSandboxRunner(PermitEnforcer(authority, PolicyEngine(("exec.command",), guard)), guard, audit)


@pytest.fixture
def available_runner(runner, monkeypatch):
    monkeypatch.setattr(runner, "is_available", lambda: True)
    return runner


def test_hardened_command_and_mount_modes(runner, tmp_path):
    args = ["python3", "-c", "print('isolated')"]
    command = runner.build_command(args, cwd=tmp_path, container_name="aica-test")
    assert command == [
        "docker", "run", "--rm", "--init", "--name", "aica-test", "--network", "none",
        "--cap-drop=ALL", "--security-opt=no-new-privileges", "--pids-limit", "64",
        "--memory", "512m", "--cpus", "1.0", "--user", "65534:65534", "--workdir", "/workspace",
        "--read-only", "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m", "--mount",
        f"type=bind,source={tmp_path},target=/workspace,readonly", "python:3.11-slim", *args,
    ]
    assert "--" not in command[:command.index(runner.config.image)]
    runner.config = DockerSandboxConfig(mount_read_only=False, read_only_root=False, network_mode="bridge")
    command = runner.build_command(args, cwd=tmp_path, container_name="aica-test")
    assert command[command.index("--mount") + 1] == f"type=bind,source={tmp_path},target=/workspace"
    assert "--read-only" not in command
    assert command[command.index("--network") + 1] == "bridge"


@pytest.mark.parametrize("image", ["", " ", "--privileged", "-v", "python slim", "python\nslim", "python\0slim", "python\x7f", "python\u200b"])
def test_image_injection_rejected(image):
    with pytest.raises(ValueError):
        DockerSandboxConfig(image=image)


@pytest.mark.parametrize("runtime", ["sh", "docker --privileged", "not-docker", "/opt/tools/sh", "docker\0"])
def test_runtime_rejected(runtime):
    with pytest.raises(ValueError):
        DockerSandboxConfig(runtime_bin=runtime)


@pytest.mark.parametrize("runtime", ["docker", "podman", "nerdctl", "/opt/tools/docker"])
def test_runtime_basename_allowed(runtime):
    assert DockerSandboxConfig(runtime_bin=runtime).runtime_bin == runtime


@pytest.mark.parametrize("fields", [
    {"network_mode": "--privileged"}, {"network_mode": "container:other"},
    {"memory": "0m"}, {"memory": "-1m"}, {"memory": "512m,other"}, {"tmpfs_size": "0"},
    {"cpus": "0"}, {"cpus": "-1"}, {"cpus": "nan"}, {"cpus": "inf"}, {"cpus": "1e1000"},
    {"pids_limit": 0}, {"pids_limit": -1}, {"pids_limit": True}, {"pids_limit": 1.5},
    {"read_only_root": "false"}, {"mount_read_only": 0}, {"user": "--root"},
    {"workdir": "workspace"}, {"workdir": "/"}, {"workdir": "/workspace,readonly"},
    {"workdir": "/workspace/../etc"}, {"workdir": "/workspace\n"},
])
def test_invalid_resource_and_mount_config(fields):
    with pytest.raises(ValueError):
        DockerSandboxConfig(**fields)


@pytest.mark.parametrize("args", ["echo unsafe", b"echo", [], ["echo", 1], ["echo\0"], iter(["echo"])])
def test_bad_args_never_reach_runtime(runner, tmp_path, args, monkeypatch):
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(TypeError):
        runner.run(args, cwd=tmp_path)
    run.assert_not_called()


def test_path_symlink_sensitive_and_missing_directory_blocked(runner, tmp_path, monkeypatch):
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    link = tmp_path / "escape"
    link.symlink_to(tmp_path.parent, target_is_directory=True)
    for cwd in (tmp_path.parent, link, tmp_path / ".env"):
        with pytest.raises(PathNotAllowed):
            runner.run(["true"], cwd=cwd)
    regular_file = tmp_path / "file"
    regular_file.write_text("not a directory")
    for cwd in (regular_file, tmp_path / "absent"):
        with pytest.raises(NotADirectoryError):
            runner.run(["true"], cwd=cwd)
    run.assert_not_called()


def test_mount_csv_and_container_name_injection_blocked(runner, tmp_path):
    directory = tmp_path / "unsafe,readonly=false"
    directory.mkdir()
    with pytest.raises(ValueError):
        runner.build_command(["true"], cwd=directory, container_name="safe")
    with pytest.raises(ValueError):
        runner.build_command(["true"], cwd=tmp_path, container_name="--privileged")


def test_permit_denial_precedes_runtime_probe(runner, tmp_path, monkeypatch):
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    runner.enforcer = PermitEnforcer(runner.enforcer.authority, PolicyEngine((), runner.path_guard))
    with pytest.raises(NotPermitted):
        runner.run(["true"], cwd=tmp_path)
    run.assert_not_called()


def test_invalid_and_empty_scope_permits_blocked(runner, tmp_path, monkeypatch):
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    empty = runner.enforcer.authority.issue(request_id="empty", allowed_capabilities=("exec.command",), side_effect_scope=())
    for token in ("invalid", empty):
        with pytest.raises(NotPermitted):
            runner.run(["true"], cwd=tmp_path, token=token)
    run.assert_not_called()


def test_start_audit_failure_prevents_container(available_runner, tmp_path, monkeypatch):
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(available_runner.audit, "record", lambda **kwargs: False)
    with pytest.raises(PermissionError, match="audit"):
        available_runner.run(["true"], cwd=tmp_path)
    run.assert_not_called()


def test_run_result_and_audit(available_runner, tmp_path, monkeypatch):
    def execute(cmd, **kwargs):
        assert available_runner.audit.tail()[-1]["event"] == "exec.container.start"
        assert kwargs == {"shell": False, "capture_output": True, "text": True, "timeout": 7, "check": False}
        return subprocess.CompletedProcess(cmd, 9, "output", "error")
    monkeypatch.setattr(subprocess, "run", execute)
    result = available_runner.run(["python3", "-c", "print('output')"], cwd=tmp_path, timeout=7)
    assert result.args == ("python3", "-c", "print('output')")
    assert (result.returncode, result.stdout, result.stderr) == (9, "output", "error")
    assert result.latency_ms > 0
    events = available_runner.audit.tail()
    assert [event["event"] for event in events] == ["exec.container.start", "exec.container.completed"]
    assert events[-1]["returncode"] == 9


@pytest.mark.parametrize("cleanup_outcome", ["success", "nonzero", "timeout", "oserror"])
def test_timeout_forces_removal_and_preserves_exception(available_runner, tmp_path, monkeypatch, cleanup_outcome):
    calls = []
    timeout = subprocess.TimeoutExpired(["docker", "run"], 0.1)
    def execute(cmd, **kwargs):
        calls.append(cmd)
        if cmd[1] == "run":
            raise timeout
        assert cmd == ["docker", "rm", "-f", calls[0][calls[0].index("--name") + 1]]
        assert kwargs["shell"] is False and kwargs["timeout"] == 5
        if cleanup_outcome == "timeout":
            raise subprocess.TimeoutExpired(cmd, 5)
        if cleanup_outcome == "oserror":
            raise OSError("runtime disappeared")
        return subprocess.CompletedProcess(cmd, int(cleanup_outcome == "nonzero"), "", "")
    monkeypatch.setattr(subprocess, "run", execute)
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        available_runner.run(["sleep", "10"], cwd=tmp_path, timeout=0.1)
    assert caught.value is timeout
    assert len(calls) == 2
    event = available_runner.audit.tail()[-1]
    assert event["event"] == "exec.container.timeout"
    assert event["cleanup"] == ("removed" if cleanup_outcome == "success" else "failed")


def test_runtime_execution_error_recorded(available_runner, tmp_path, monkeypatch):
    monkeypatch.setattr(subprocess, "run", Mock(side_effect=OSError("runtime disappeared")))
    with pytest.raises(OSError):
        available_runner.run(["true"], cwd=tmp_path)
    assert available_runner.audit.tail()[-1]["event"] == "exec.container.failed"


@pytest.mark.parametrize("probe", ["missing", "nonzero", "timeout", "oserror", "success"])
def test_availability_probe(runner, monkeypatch, probe):
    monkeypatch.setattr("aica_orch.runtime.docker_sandbox.shutil.which", lambda runtime: None if probe == "missing" else runtime)
    run = Mock(return_value=subprocess.CompletedProcess([], int(probe == "nonzero")))
    if probe == "timeout":
        run.side_effect = subprocess.TimeoutExpired(["docker", "info"], 3)
    elif probe == "oserror":
        run.side_effect = OSError("daemon unavailable")
    monkeypatch.setattr(subprocess, "run", run)
    assert runner.is_available() == (probe == "success")
    if probe == "missing":
        run.assert_not_called()
    else:
        run.assert_called_once_with(["docker", "info"], shell=False, capture_output=True, text=True, timeout=3.0, check=False)


def test_unavailable_runtime_audited(runner, tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "is_available", lambda: False)
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(SandboxUnavailableError):
        runner.run(["true"], cwd=tmp_path)
    run.assert_not_called()
    assert runner.audit.tail()[-1]["event"] == "exec.container.unavailable"


@pytest.fixture
def live_runner(runner, tmp_path):
    if not runner.is_available():
        pytest.skip("Docker CLI is not installed or the daemon is unavailable")
    workspace = tmp_path / "workspace"
    workspace.mkdir(mode=0o777)
    workspace.chmod(0o777)
    return runner, workspace


@pytest.mark.live_docker
def test_live_container_stdout(live_runner):
    runner, cwd = live_runner
    result = runner.run(["python3", "-c", "print('isolated')"], cwd=cwd)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "isolated"


@pytest.mark.live_docker
def test_live_root_and_workspace_read_only(live_runner):
    runner, cwd = live_runner
    script = """
import os
for path in ('/', '/workspace'):
    assert os.statvfs(path).f_flag & os.ST_RDONLY, path
    try:
        with open(path + '/write-probe', 'w') as stream:
            stream.write('must fail')
    except OSError:
        pass
    else:
        raise AssertionError('write succeeded: ' + path)
print('writes blocked')
"""
    result = runner.run(["python3", "-c", script], cwd=cwd)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "writes blocked"
    assert not (cwd / "write-probe").exists()


@pytest.mark.live_docker
def test_live_network_none(live_runner):
    runner, cwd = live_runner
    # RFC 5737 TEST-NET-1: no real external service is contacted.
    script = f"""
import socket
assert {{name for _, name in socket.if_nameindex()}} <= {{'lo'}}
with socket.socket() as connection:
    connection.settimeout(2)
    try:
        connection.connect(('192.0.2.1', 80))
    except OSError as exc:
        assert exc.errno == {errno.ENETUNREACH}, repr(exc)
    else:
        raise AssertionError('external network reachable')
print('network blocked')
"""
    result = runner.run(["python3", "-c", script], cwd=cwd)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "network blocked"
