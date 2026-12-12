import os
import pytest
from aica_orch.security.path_guard import PathGuard, PathNotAllowed


def test_root_relative_and_env(tmp_path, monkeypatch):
    guard = PathGuard([tmp_path])
    monkeypatch.chdir(tmp_path)
    assert guard.ensure_allowed("sub/../file") == tmp_path / "file"
    with pytest.raises(PathNotAllowed):
        guard.ensure_allowed("../escape")
    monkeypatch.delenv("AICA_ALLOWED_ROOTS", raising=False)
    assert PathGuard.from_env().roots == (tmp_path,)
    monkeypatch.setenv("AICA_ALLOWED_ROOTS", str(tmp_path) + os.pathsep + str(tmp_path / "second"))
    assert len(PathGuard.from_env().roots) == 2


def test_symlink_escape_and_sensitive_alias(tmp_path):
    root = tmp_path / "safe"
    root.mkdir()
    (root / "escape").symlink_to(tmp_path, target_is_directory=True)
    (root / "secret-alias").symlink_to(root / ".env")
    for path in (root / "escape" / "outside", root / "secret-alias"):
        with pytest.raises(PathNotAllowed):
            PathGuard([root]).ensure_allowed(path)


@pytest.mark.parametrize("name", [".env", ".env.local", ".git/hooks/pre-commit", "certificate.pem", "private.key", "id_rsa", "id_ed25519", ".ENV", "deep/.env/config"])
def test_sensitive_paths(tmp_path, name):
    with pytest.raises(PathNotAllowed):
        PathGuard([tmp_path]).ensure_allowed(tmp_path / name)


def test_delete_root_and_prefix(tmp_path):
    guard = PathGuard([tmp_path])
    with pytest.raises(PathNotAllowed):
        guard.ensure_deletable(tmp_path)
    with pytest.raises(PathNotAllowed):
        guard.ensure_allowed(str(tmp_path) + "-escape")
    assert guard.ensure_deletable(tmp_path / "file") == tmp_path / "file"
