"""Show hardened argv, then run only when a container runtime is available."""
from pathlib import Path
import secrets
import shlex
from tempfile import TemporaryDirectory

from aica_orch.kernel.enforce import PermitEnforcer
from aica_orch.kernel.permit import PermitAuthority
from aica_orch.kernel.policy import PolicyEngine
from aica_orch.runtime import DockerSandboxRunner
from aica_orch.security.exec_audit import ExecAudit
from aica_orch.security.path_guard import PathGuard


def main():
    with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
        root = Path(folder)
        workspace = root / "workspace"
        workspace.mkdir(mode=0o755)
        guard = PathGuard([workspace])
        authority = PermitAuthority({"v1": secrets.token_bytes(32)}, ephemeral=True)
        audit = ExecAudit(root / "audit.jsonl")
        runner = DockerSandboxRunner(PermitEnforcer(authority, PolicyEngine(("exec.command",), guard)), guard, audit)
        args = ["python3", "-c", "print('docker sandbox ok')"]
        print("Hardened argv:", shlex.join(runner.build_command(args, cwd=workspace, container_name="aica-demo-preview")))
        if not runner.is_available():
            print("Docker CLI or daemon unavailable. Install/start Docker and pull python:3.11-slim to run this demo.")
            return
        token = authority.issue(request_id="container-demo", allowed_capabilities=("exec.command",),
                                side_effect_scope=(str(workspace),))
        result = runner.run(args, cwd=workspace, token=token)
        assert result.returncode == 0, result.stderr
        print(result.stdout.strip())
        print(f"Container latency: {result.latency_ms:.2f} ms; audit events: {len(audit.tail())}")


if __name__ == "__main__":
    main()
