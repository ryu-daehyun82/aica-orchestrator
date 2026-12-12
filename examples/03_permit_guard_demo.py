"""Verify path, empty-scope and argv boundaries using only local temporary files."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from aica_orch.kernel.enforce import PermitEnforcer
from aica_orch.kernel.permit import PermitAuthority
from aica_orch.kernel.policy import PolicyEngine
from aica_orch.runtime.sandbox import LocalGuardedRunner
from aica_orch.security.exec_audit import ExecAudit
from aica_orch.security.path_guard import PathGuard, PathNotAllowed


def main():
    with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
        root = Path(folder)
        safe = root / "safe"
        safe.mkdir()
        (safe / "escape").symlink_to(root, target_is_directory=True)
        guard = PathGuard([safe])
        for candidate in (root / "outside", safe / "escape" / "outside"):
            try:
                guard.ensure_allowed(candidate)
            except PathNotAllowed:
                print("Blocked path escape")
            else:
                raise AssertionError("Path escape was accepted")
        authority = PermitAuthority.from_env()
        token = authority.issue(request_id="demo", allowed_capabilities=("exec.command",), side_effect_scope=())
        assert not authority.verify(token).allows("exec.command", str(safe))
        audit = ExecAudit(safe / "audit.jsonl")
        runner = LocalGuardedRunner(PermitEnforcer(authority, PolicyEngine(("exec.command",), guard), audit), guard, audit)
        result = runner.run([sys.executable, "-c", "print('argv execution succeeded')"], cwd=safe)
        assert result.returncode == 0
        try:
            runner.run("echo blocked", cwd=safe)
        except TypeError:
            print("Blocked string command; shell=False argv run:", result.stdout.strip())
        else:
            raise AssertionError("String command was accepted")
        print("Empty scope blocked; audit events:", len(audit.tail()))


if __name__ == "__main__":
    main()
