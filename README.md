# aica-orchestrator

[![CI](https://github.com/ryu-daehyun82/aica-orchestrator/actions/workflows/ci.yml/badge.svg)](https://github.com/ryu-daehyun82/aica-orchestrator/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11+-blue.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**AI Execution Governance & Hybrid Routing Kernel.** A library-first Python core for signed permits, bounded budget reservations, idempotent inference, guarded local operations and local-to-cloud model routing.

**AI 실행 통제 및 하이브리드 라우팅 커널.** 서명 허가, 예산 예약, 멱등 추론, 로컬 작업 보호와 로컬→클라우드 모델 라우팅을 제공하는 Python 라이브러리입니다.

```mermaid
flowchart LR
    HTTP[HTTP ScopeGuard] --> Envelope
    Library[Library call] --> Envelope
    Envelope --> Ledger[Idempotency ledger]
    Ledger --> Policy[COMMIT / DEFER / REJECT]
    Policy --> Budget[Budget reservation]
    Budget --> Permit[HMAC execution permit]
    Permit --> Router[Pure inference router]
    Router --> Local[Local model]
    Local -->|failure and permitted fallback| Cloud[Cloud model]
    Router --> Settlement[Atomic cost + result settlement]
    Permit --> Runner[Explicit local or container runner]
    Runner --> Guards[PathGuard + mandatory ExecAudit]
```

Requires Python 3.11+. / Python 3.11 이상이 필요합니다.

## Five-minute library quickstart / 라이브러리 시작

```sh
python -m venv .venv
. .venv/bin/activate
pip install -e '.[server,dev]'
python examples/01_library_quickstart.py
python examples/02_hybrid_routing_demo.py
python examples/03_permit_guard_demo.py
pytest -v -m "not live_docker and not live_ollama"
```

All three examples run offline with temporary files inside the checkout. The second uses fake providers to simulate local failure and cloud settlement; its cost is fixture data, not a provider benchmark. The first shows `ExecuteInput` → `await engine.execute(...)` and replay without a server.

세 예제는 저장소 내부 임시 파일로 오프라인 실행합니다. 두 번째 예제의 클라우드 호출과 비용은 모의 데이터입니다. 첫 번째 예제는 서버 없이 엔진 실행과 동일 키 재응답을 보여 줍니다.

## Five-minute server quickstart / 서버 시작

```sh
cp config/models.example.yaml config/models.yaml
cp config/policy.example.yaml config/policy.yaml
export AICA_ENV=development
export AICA_MODELS_PATH=config/models.yaml
export AICA_POLICY_PATH=config/policy.yaml
# Configure your local endpoint or export OPENAI_API_KEY in your shell.
uvicorn aica_orch.server.app:create_app --factory --host localhost --port 8000 --no-proxy-headers
```

```sh
curl http://localhost:8000/health
curl http://localhost:8000/v1/execute \
  -H 'Content-Type: application/json' \
  -d '{"instruction":"Say hello","idempotency_key":"example-1","context":"Be concise"}'
```

The server requires an available configured model for inference. For offline HTTP execution, enable `offline_demo` and disable the other models in your local model configuration. The factory constructs resources during application startup; importing any module creates no ledger, log directory or background worker. Configuration paths are relative to the working directory. `.env.example` is a reference; the package does not automatically load `.env`.

서버 추론에는 설정한 모델이 필요합니다. 오프라인 HTTP 실행은 로컬 설정에서 `offline_demo`만 활성화하면 됩니다. 리소스는 앱 시작 시 생성하며 모듈 import만으로 DB·로그·백그라운드 작업을 만들지 않습니다. `.env`는 자동 로드하지 않으므로 환경변수를 직접 설정하세요.

## Security and operating contract / 보안 및 운영 계약

- `AICA_PERMIT_SECRET` is mandatory outside development/test. A single secret or `kid:secret,kid:secret` map is supported; the first key signs, all configured keys verify. Development/test may use an ephemeral key. Configure the same stable key map across workers. Empty permit scopes authorize nothing; every guarded operation verifies the signature, expiry, capability and scope again.
- Only `/health` and `/healthz` are public. Unknown routes, `/docs` and `/openapi.json` require admin. `admin` includes `ai` and `read`; `ai` includes `read`. Set `AICA_API_TOKENS` using `token:ai,read;token:admin` entries. Without tokens, protected routes accept only exact loopback peers. Untrusted proxy headers are rejected; trusted forwarded origins must also be loopback in unauthenticated mode. Disable server proxy-header rewriting so ScopeGuard sees the actual peer. No wildcard CORS origins are allowed.
- `PathGuard` resolves symlinks and blocks root escapes, sensitive paths and root deletion. `LocalGuardedRunner` requires an argument sequence, `shell=False`, a permitted working directory and a successful audit write before operations. It does **not** isolate child processes: explicitly running an interpreter or shell can access other resources under the process account. Use only trusted commands and trees; path checks do not eliminate concurrent symlink replacement races. Directory deletion is empty-directory only. Move requires permission for both source and destination. Use the explicit `DockerSandboxRunner` below for container restrictions.
- The router returns inference text only. An execution request's `capability` gates inference and issues a permit fingerprint (`permit_id`); it never automatically runs commands or applies generated files. Invoke guarded helpers explicitly with locally issued signed tokens. Tokens are not returned by HTTP execution.
- SQLite uses one WAL file with explicitly closed connections. A matching completed key replays its stored result; a different request hash conflicts. DEFER/REJECT are stored terminal responses; use a new key after approval changes. FAILED and stale RUNNING entries may retry. Reserve the **whole `max_cost` ceiling**, then settle actual reported usage atomically with the completed result. Estimates must be within that ceiling. Limits use UTC day/month boundaries and count active reservations conservatively across both periods.
- Provider usage/prices are externally supplied. Incorrect prices, missing usage, billable failed calls, cancellation or provider overruns can make actual billing exceed a reservation. Reported overruns are recorded as spent and return `COST_EXCEEDED`; no retrospective accounting can stop a provider's charge. Set reservation TTL and stale timeout beyond your longest legitimate call. Crash recovery/stale retries are at-least-once provider calls, not exactly-once billing; this phase does not implement distributed leases or upstream idempotency.
- Audit values are masked for common credential formats, and new audit files use mode `0600`. Never put secrets in prompts or arbitrary output fields; pattern redaction is not a complete data-loss prevention system. Telemetry sinks are optional and cannot invalidate an already settled execution.

운영 환경은 고정 서명 키와 API 토큰을 설정해야 합니다. 빈 허가 범위는 전체 거부이며, 등록하지 않은 경로는 관리자 권한을 요구합니다. 프록시 사용 시 실제 연결 주체를 보존하고 신뢰 프록시를 명시하세요. 로컬 실행기는 OS 샌드박스가 아니며 신뢰한 명령에만 사용해야 합니다. 추론 결과는 자동 실행하지 않습니다. 예산은 `max_cost` 전체를 예약하고 실제 보고 비용을 정산합니다. 모델 단가·사용량 오류나 이미 발생한 외부 과금까지 차단하지는 못합니다. 멱등 원장은 완료본 재응답을 제공하며 장애 후 외부 호출의 정확히 한 번 과금은 보장하지 않습니다.

## Configuration and surface / 설정과 API

`config/models.example.yaml` contains external model IDs, illustrative prices, tiers and adapter settings. Replace prices with verified provider rates. `timeout_seconds` defaults to 60 and must be finite and positive; it configures HTTP request timeouts. Optional `task_types` restrict model eligibility. `prefer_model` takes priority; otherwise local models precede cloud candidates. Request metadata supports `tier: local|cloud` and `allow_cloud_fallback: false`. HTTP adapters forward context as a system message and instruction as a user message. `litellm` is lazy-loaded only when selected and requires `pip install -e '.[litellm]'`.

`config/policy.example.yaml` configures capabilities, daily/monthly/per-request limits and permit TTL. `AICA_ALLOWED_ROOTS` uses the platform path separator and defaults to the working directory. `AICA_LEDGER_PATH`, `AICA_EXEC_AUDIT`, `AICA_CORS_ORIGINS`, `AICA_API_TOKENS` and `AICA_TRUSTED_PROXIES` configure persistence and exposure. Environment secret values belong outside source control.

| Endpoint | Required scope | Behavior |
|---|---|---|
| `GET /health`, `GET /healthz` | public | Minimal liveness only |
| `POST /v1/execute` | ai | Strict request schema, inference and replay |
| `GET /v1/executions/{key}` | read | Stored execution status and result |
| `GET /v1/audit?n=50` | admin | Masked audit tail |

## Live Ollama / 실제 로컬 모델 검증

Start Ollama and install a chat model before running:

```sh
export OLLAMA_BASE_URL=http://localhost:11434
# Optional: choose an installed chat model explicitly.
export AICA_LIVE_OLLAMA_MODEL=gemma3:4b
PYTHONPATH=src python examples/04_live_ollama_demo.py
PYTHONPATH=src pytest -v -s -m live_ollama
```

Without `AICA_LIVE_OLLAMA_MODEL`, the demo prefers installed `gemma3:4b` or `qwen2.5:7b-instruct`, then another model whose name does not suggest embeddings. This fallback is a name heuristic; use the explicit override for unusual model names. An unreachable or inaccessible endpoint makes the demo exit 0 with a message and the tests skip. An explicitly requested missing model or a failed inference fails verification.

`config/models.ollama.example.yaml` configures both native `/api/chat` and OpenAI-compatible `/v1/chat/completions` routes. The demo runs one native inference through `OrchestratorEngine` and a temporary `SQLiteLedgerStore`, checks a system-context response rule, then replays the same key without another native model call. It also checks `/v1/models` health and performs one compatible inference. Output includes the selected model, response, provider-reported input/output tokens and wall-clock adapter latency. The latency includes request overhead and possible model loading; a single call is not a throughput benchmark. Temporary data stays inside the checkout and is removed afterward.

실제 토큰·지연시간은 API 호출이 성공했을 때만 출력합니다. 로컬 접근 제한이나 Ollama 미기동으로 skip된 결과는 실측 성공이 아닙니다. 예제 단가는 0이며 하드웨어·전력 비용을 측정하지 않습니다. 이 테스트는 외부 클라우드 모델을 호출하지 않습니다.

## Docker Sandbox / 컨테이너 실행

```sh
docker pull python:3.11-slim
PYTHONPATH=src python examples/05_docker_sandbox_demo.py
PYTHONPATH=src pytest -v -m live_docker
```

The demo builds `PermitAuthority`, `PermitEnforcer`, `PathGuard` and `ExecAudit`, prints the hardened argv and runs `python3` in the container when Docker is available. Without the CLI or daemon it exits 0 after printing guidance. `DockerSandboxRunner.run()` itself raises `SandboxUnavailableError` and records the unavailable attempt. The runner verifies the allowed directory and `exec.command` permit before probing the runtime; it refuses to launch a container if its start audit cannot be written.

```python
from aica_orch.runtime import DockerSandboxConfig, DockerSandboxRunner

# Use the enforcer, guard, audit and signed token constructed in example 05.
runner = DockerSandboxRunner(enforcer, guard, audit, DockerSandboxConfig())
result = runner.run(["python3", "-c", "print('isolated')"], cwd=workspace, token=token)
```

Defaults: network `none`, all capabilities dropped, no new privileges, UID:GID `65534:65534`, 512 MB memory, 1 CPU, 64 PIDs, read-only root, read-only `/workspace` bind mount, and a 64 MB `noexec,nosuid` `/tmp` tmpfs. Writable workspace access requires explicitly setting `DockerSandboxConfig(mount_read_only=False)` and suitable directory ownership/permissions. The root remains read-only unless separately disabled. Network modes are restricted to `none`, `bridge` or `host`; changing the default enables additional network access. Runtime basenames are restricted to `docker`, `podman` or `nerdctl`; only Docker is targeted by the live CI job. On a command timeout the runner attempts bounded `rm -f` cleanup, audits its outcome and re-raises the timeout. Check the audit for cleanup failures if a daemon becomes unreachable.

Containers share the host kernel and rely on a trusted local runtime, image and daemon configuration. This is not VM isolation or a guarantee against kernel vulnerabilities. A remote Docker context may resolve bind sources on another machine; use a local daemon with access to the intended workspace. The **entire mounted tree** is visible, including sensitive descendants; `PathGuard` checks the directory path, not every file inside it. Mount a dedicated tree with only intended inputs. Read-only mounts do not hide data, and path checks cannot prevent concurrent host-side path replacement. The container user needs directory read/traverse permissions. No Docker socket or host environment credentials are forwarded by the runner.

단위 테스트는 argv, permit·경로·감사 차단과 timeout 정리를 mock으로 확인합니다. `live_docker` 3건은 실제 컨테이너의 stdout, 루트·작업공간 쓰기 차단, 외부 네트워크 차단을 검사하며 Docker 미설치/데몬 미기동이면 skip합니다. GitHub Actions의 `docker-sandbox` job은 `ubuntu-latest`에서 Docker 확인과 이미지 pull 후 실제 테스트를 실행하도록 구성했습니다. 구성 추가만으로 CI 실행 성공을 주장하지 않습니다.

실제 모델·단가·성능 측정 없이 절감률이나 지연 벤치마크를 주장하지 않습니다. 기본 테스트는 합성 키, 임시 DB, FakeProvider 및 HTTP MockTransport를 사용하며 Python 3.11/3.12 CI에서 live marker를 제외합니다. Live 검증은 위 명령으로 별도 실행하고 통과·실패·skip을 구분해야 합니다. 외부 클라우드 모델, 선택 LiteLLM, 다른 컨테이너 런타임과 다중 호스트 운영은 별도 검증 대상입니다.

## Related Projects / 관련 프로젝트

| Repository | Role |
|---|---|
| [`dev-verify-core`](https://github.com/ryu-daehyun82/dev-verify-core) | AI coding verification core engine (AST, FTS5 RAG, LogicIR, approval gates) |
| [`dev-verify-cli`](https://github.com/ryu-daehyun82/dev-verify-cli) | Local append-only verification CLI with frozen test oracles and hash-chained SQLite ledger |
| [`llm-safety-guard`](https://github.com/ryu-daehyun82/llm-safety-guard) | Multi-layer LLM safety guards, constitution policy engine, WriteGate and Context Trust Gate |
| [`hallucination-cure`](https://github.com/ryu-daehyun82/hallucination-cure) | Evidence-bound three-valued (`TRUE` / `FALSE` / `UNKNOWN`) claim verification gate |

MIT © AICA Contributors.
