import json
import stat
from concurrent.futures import ThreadPoolExecutor
from aica_orch.security.exec_audit import ExecAudit


def test_redaction_permissions_and_corruption(tmp_path):
    audit = ExecAudit(tmp_path / "logs" / "audit.jsonl")
    assert not audit.path.exists()
    assert audit.record(command="tool sk-synthetic-example tok_synthetic_example Bearer synthetic-example password=example api_key=example", error="password='two words'", metadata={"token": "synthetic-example"})
    entry = audit.tail()[0]
    assert "synthetic" not in json.dumps(entry)
    assert "two words" not in entry["error"]
    assert stat.S_IMODE(audit.path.stat().st_mode) == 0o600
    with audit.path.open("a") as stream:
        stream.write("broken\n[]\n")
    assert len(audit.tail()) == 1
    assert audit.tail(0) == []


def test_audit_threads_and_failure(tmp_path):
    audit = ExecAudit(tmp_path / "audit.jsonl")
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(lambda index: audit.record(index=index), range(100)))
    assert len(audit.tail(200)) == 100
    assert not ExecAudit(tmp_path).record(command="blocked")
    assert ExecAudit(tmp_path / "absent").tail() == []
