import ast
import json
import os
from pathlib import Path
import subprocess
import sys

SOURCE = Path(__file__).resolve().parents[1] / "src"


def test_source_ast_hygiene():
    forbidden_home = "/" + "Users" + "/"
    for path in SOURCE.rglob("*.py"):
        text = path.read_text()
        assert forbidden_home not in text
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, str(path)
            if isinstance(node, ast.Call):
                assert not (isinstance(node.func, ast.Name) and node.func.id in {"eval", "exec"}), str(path)
                for keyword in node.keywords:
                    assert not (keyword.arg == "shell" and isinstance(keyword.value, ast.Constant) and keyword.value.value is True), str(path)
                if isinstance(node.func, ast.Attribute) and node.func.attr in {"execute", "executemany", "executescript"} and node.args:
                    assert not isinstance(node.args[0], ast.JoinedStr), str(path)


def test_all_imports_create_no_files_threads_or_resources(tmp_path):
    modules = [".".join(path.relative_to(SOURCE).with_suffix("").parts).removesuffix(".__init__") for path in SOURCE.rglob("*.py")]
    # Import every core/server module in a new interpreter, with bytecode writes disabled.
    script = """
import importlib, json, pathlib, sys, threading, sqlite3, subprocess
root = pathlib.Path.cwd()
before = set(root.rglob('*'))
threads = threading.active_count()
def forbidden(*args, **kwargs):
    raise AssertionError('Import attempted resource creation')
sqlite3.connect = forbidden
subprocess.Popen = forbidden
for name in json.loads(sys.argv[1]):
    importlib.import_module(name)
assert threading.active_count() == threads
assert set(root.rglob('*')) == before
"""
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(SOURCE)}
    subprocess.run([sys.executable, "-B", "-c", script, json.dumps(modules)], cwd=tmp_path, env=env, check=True, capture_output=True)
    assert list(tmp_path.iterdir()) == []
