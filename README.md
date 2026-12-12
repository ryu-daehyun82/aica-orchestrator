# aica-orchestrator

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
    Permit --> Runner[Explicit local runner]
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
pytest -v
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
- `PathGuard` resolves symlinks and blocks root escapes, sensitive files and root deletion. `LocalGuardedRunner` requires an argument sequence, `shell=False`, a permitted working directory and a successful audit write before operations. It does **not** isolate child processes: explicitly running an interpreter or shell can access other resources under the process account. Use only trusted commands and trees; path checks do not eliminate concurrent symlink replacement races. Directory deletion is empty-directory only. Move requires permission for both source and destination. OS/container isolation is outside this phase.
- The router returns inference text only. An execution request's `capability` gates inference and issues a permit fingerprint (`permit_id`); it never automatically runs commands or applies generated files. Invoke guarded helpers explicitly with locally issued signed tokens. Tokens are not returned by HTTP execution.
- SQLite uses one WAL file with explicitly closed connections. A matching completed key replays its stored result; a different request hash conflicts. DEFER/REJECT are stored terminal responses; use a new key after approval changes. FAILED and stale RUNNING entries may retry. Reserve the **whole `max_cost` ceiling**, then settle actual reported usage atomically with the completed result. Estimates must be within that ceiling. Limits use UTC day/month boundaries and count active reservations conservatively across both periods.
- Provider usage/prices are externally supplied. Incorrect prices, missing usage, billable failed calls, cancellation or provider overruns can make actual billing exceed a reservation. Reported overruns are recorded as spent and return `COST_EXCEEDED`; no retrospective accounting can stop a provider's charge. Set reservation TTL and stale timeout beyond your longest legitimate call. Crash recovery/stale retries are at-least-once provider calls, not exactly-once billing; this phase does not implement distributed leases or upstream idempotency.
- Audit values are masked for common credential formats, and new audit files use mode `0600`. Never put secrets in prompts or arbitrary output fields; pattern redaction is not a complete data-loss prevention system. Telemetry sinks are optional and cannot invalidate an already settled execution.

운영 환경은 고정 서명 키와 API 토큰을 설정해야 합니다. 빈 허가 범위는 전체 거부이며, 등록하지 않은 경로는 관리자 권한을 요구합니다. 프록시 사용 시 실제 연결 주체를 보존하고 신뢰 프록시를 명시하세요. 로컬 실행기는 OS 샌드박스가 아니며 신뢰한 명령에만 사용해야 합니다. 추론 결과는 자동 실행하지 않습니다. 예산은 `max_cost` 전체를 예약하고 실제 보고 비용을 정산합니다. 모델 단가·사용량 오류나 이미 발생한 외부 과금까지 차단하지는 못합니다. 멱등 원장은 완료본 재응답을 제공하며 장애 후 외부 호출의 정확히 한 번 과금은 보장하지 않습니다.

## Configuration and surface / 설정과 API

`config/models.example.yaml` contains external model IDs, illustrative prices, tiers and adapter settings. Replace prices with verified provider rates. Optional `task_types` restrict model eligibility. `prefer_model` takes priority; otherwise local models precede cloud candidates. Request metadata supports `tier: local|cloud` and `allow_cloud_fallback: false`. HTTP adapters forward context as a system message and instruction as a user message. `litellm` is lazy-loaded only when selected and requires `pip install -e '.[litellm]'`.

`config/policy.example.yaml` configures capabilities, daily/monthly/per-request limits and permit TTL. `AICA_ALLOWED_ROOTS` uses the platform path separator and defaults to the working directory. `AICA_LEDGER_PATH`, `AICA_EXEC_AUDIT`, `AICA_CORS_ORIGINS`, `AICA_API_TOKENS` and `AICA_TRUSTED_PROXIES` configure persistence and exposure. Environment secret values belong outside source control.

| Endpoint | Required scope | Behavior |
|---|---|---|
| `GET /health`, `GET /healthz` | public | Minimal liveness only |
| `POST /v1/execute` | ai | Strict request schema, inference and replay |
| `GET /v1/executions/{key}` | read | Stored execution status and result |
| `GET /v1/audit?n=50` | admin | Masked audit tail |

실제 모델·단가·성능 측정 없이 절감률이나 지연 벤치마크를 주장하지 않습니다. 테스트는 합성 키, 임시 DB, FakeProvider 및 HTTP MockTransport를 사용합니다. 실제 외부 모델, 선택 LiteLLM, 다중 호스트 운영과 컨테이너 격리는 별도 검증 대상입니다.

MIT © AICA Contributors.
