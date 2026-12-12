# Kosh Finance Loan Verification

Digital Darwin Home Assignment, Section A. The system classifies synthetic loan
documents in English, Hindi, and Hinglish, extracts the evidence, and evaluates
seven KYC rules. The decision is approve, reject, or escalate. An unclear
request gets a clarification question. An unsupported request gets an
abstention.

The four agents run through a compiled LangGraph workflow with three MCP
servers, a deterministic rule engine, and a JSONL tracer. The batch CLI
runs the workflow for each input case. The 20-case evaluation scores model
answers and execution traces.

## Setup

Use Python 3.11, uv, and PowerShell. From the repository root:

```powershell
Set-Location section_a
uv sync --locked --python 3.11
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

On Linux or macOS, use the pinned requirements with a Python 3.11 virtual environment.

```bash
cd section_a
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
test -f .env || cp .env.example .env
```

Set the following values in `.env` or in the process environment.

| Variable | Value |
| --- | --- |
| `DATA_DB` | `data/kosh_finance.db` for the bundled SQLite fixture |
| `DOCS_DIR` | `data/docs` for the bundled UTF-8 text documents |
| `LLM_BASE_URL` | The base URL of an OpenAI-compatible API |
| `LLM_API_KEY` | The configured provider credential |
| `LLM_MODEL` | A model offered by that endpoint with function tool-calling support |

Relative data paths resolve from `section_a/`. Absolute paths can point to
another dataset with the same schema. Offline tests use mocked model responses
and require the bundled data paths. The live checks also require the three LLM
settings. Keep credentials in the ignored `.env`.

The Python project declares `mcp>=2,<3`. The uv lock resolves MCP **2.3.0**.
`requirements.txt` is an exact-version export of the lock and includes
platform markers for dependencies that apply only on certain systems.

## Run and test

Run all commands from `section_a/`.

```powershell
uv run python -m pytest -q
uv run ruff check .
```

The tests cover the deterministic rules, model budget, MCP calls over real
stdio subprocesses, tool scoping, redaction, and the orchestrator's handoffs and
answer assembly.

Run individual live checks with the configured model.

```powershell
uv run python -m scripts.check_llm
uv run python -m scripts.check_tool_calling
uv run python -m scripts.check_agents
```

`check_llm` checks the provider connection. `check_tool_calling` lets the model
select an MCP tool for a product-policy question. `check_agents` checks the
classifier and extractor against the bundled Hindi fixture for `C0001` and
writes `out/smoke/traces/C0001.jsonl`. These checks consume provider quota.

## Architecture

| Component | Responsibility |
| --- | --- |
| `app/graph.py` | Compile and run the shared-state workflow with per-case dependencies and conditional routing |
| `app/run.py` | Stream JSONL requests, validate input, and write results and per-case traces |
| `agents/orchestrator.py` | Interpret the request, create the verification plan, delegate, and assemble the response |
| `agents/classifier.py` | Discover document IDs, retrieve sanitized text, and classify each document |
| `agents/extractor.py` | Extract fields per document and retain the source document ID |
| `agents/verifier.py` | Gather case, applicant, history, and product evidence and apply deterministic rules |
| `app/mcp_client.py` | Start MCP servers, discover tool schemas, route calls, retry failures, and normalize responses |
| `app/state.py`, `app/schemas.py` | Hold shared case state and validate agent messages, model outputs, and final answers |
| `utils/rules.py`, `utils/tracing.py` | Apply KYC policy and write per-case JSONL traces |

### LangGraph workflow

```mermaid
flowchart LR
    Start --> Orchestrator
    Orchestrator -->|Verify| Classifier
    Orchestrator -->|Clarification or abstention| Finish
    Classifier --> Extractor
    Extractor --> Verifier
    Verifier --> Assemble[Assemble answer]
    Assemble --> Finish
```

The Python entry point is `app.graph.run_case`. It accepts a case ID, request
text, and optional `as_of`, plus an initialized MCP client, model, and optional
tracer. It captures the current time in IST once when `as_of` is omitted. Each
invocation creates one model budget and gives all four agents access to it
through the graph runtime context. Evidence, messages, and shared notes pass
through the case state. Live model and MCP objects stay in the runtime context.
The node order keeps classification and extraction available before the verifier
runs. [LangGraph Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)

### Orchestrator

The planner uses one budgeted model call for a nonblank request. It identifies
whether to verify a case, ask a question, or abstain. A verification plan
delegates classification, extraction, and rule verification in dependency
order. The orchestrator sends each task and receives an evidence summary as JSON
with `from`, `to`, `goal`, and `inputs`. The case state retains shared notes
and carries the evidence used by each agent.

The answer copies the verifier's decision and reason codes. Each extracted
field is reported when the available values agree. Conflicting or unavailable
values are represented as `null`. Name agreement uses Unicode, case, and
whitespace normalization. The officer note comes from the structured decision
and missing-document count.

A response with `needs_clarification` uses
`final_answer: {"question": "..."}`. An `abstained` response uses
`final_answer: {"reason": "..."}`.

A classification handoff uses this structure.

```json
{"from":"orchestrator","to":"classifier_agent","goal":"Classify documents","inputs":{"case_id":"C0001"}}
```

### MCP tools and model budget

| stdio server | Assignment tools | Additional tools |
| --- | --- | --- |
| `doc_store` | `case_docs`, `doc_get_text`, `product_get` | `case_docs_get_text` retrieves and sanitizes all texts for the requested case |
| `case_db` | `applicant_get`, `case_get`, `case_history` | `case_get_context` retrieves the case, registered applicant, and history in one call |
| `kyc_rules` | `validate_id_format`, `name_match_score`, `required_docs` | `evaluate_case` exposes the deterministic K01–K07 engine over MCP |

The MCP client discovers tool definitions at runtime. Each tool-enabled agent
binds only the schemas it can use with its current evidence. For example,
the classifier discovers case document IDs before it exposes text retrieval.
The model supplies arguments and can choose between individual and batch reads.
The application verifies case and document scope before running each call.
Each model request includes the current scoped identifiers and tool schema, so
providers can validate calls against the tools offered in that request.

An `LLMBudget` belongs to one case. Every attempted model request consumes a
call, including provider failures and explicit corrections. ChatOpenAI
automatic retries are disabled and the budget refuses an eleventh call.
MCP calls have their own retry policy. The client retries a failed tool once
and raises a sanitized error after the second failure. The graph's error handler
ends the case with `status: abstained`, a reason in `final_answer`, and empty
citations. It records the failed agent, a stable error code, and the model call
count. Error and final trace entries use fixed text for provider failure, budget
exhaustion, incomplete evidence, invalid agent output, and unexpected errors.
Repeated case invocations can continue using the same MCP session.

## Verification policy

The verifier uses MCP to fetch the case, registered applicant, applicant history,
and product document requirements. The model can request the first three records
together with `case_get_context` and obtain the requirements via either
`required_docs` or `product_get`. Python checks
each tool's arguments against the current case or its retrieved identifiers.
The verifier passes structured evidence to the same deterministic rule engine
used by the `evaluate_case` MCP tool. Its model requests include the tools and
their scoped identifier arguments. The document store's Boolean Aadhaar flag
is used directly for K07.

- K01 reads required types from the product record.
- K02 includes a previous rejection at exactly 60 days and excludes the current
  case and future rejections. K03 applies once any address proof is more than
  90 days old. Date-only evidence uses calendar days relative to the reference
  date. Timestamp evidence uses elapsed time. Naive timestamps use IST.
- K04 compares dates of birth present across documents. The registered
  applicant's DOB is outside that comparison.
- K05 uses `PL`, the personal-loan code defined in the assignment. Any salary
  slip below three times EMI triggers K05. Equality passes. A missing required
  salary slip triggers K01.
- K06 takes the minimum RapidFuzz ratio across the registered name and extracted
  document names after Unicode, case, and whitespace normalization. A score of
  exactly 0.85 passes.
- K07 uses the pre-redaction detection flag from the document store.

With complete evidence, the engine returns every applicable code. Any K04–K07
code produces a rejection. Otherwise K01–K03 produce an escalation. Missing
fields required to evaluate a rule, such as an address proof's issue date, produce
an abstained result with an insufficient-evidence reason.

## Data and privacy

The bundled SQLite database has **1,188 rows** and is accompanied by **642 text
documents**. The document naming convention is `data/docs/<doc_id>.txt`. The
document ID comes from the database and may have any evaluator-supplied format
compatible with a filename.

| Table | Columns | Bundled rows |
| --- | --- | ---: |
| `applicants` | `applicant_id, name, dob` | 219 |
| `cases` | `case_id, applicant_id, product_code, emi_inr, status, decided_at, reason_codes` | 323 |
| `products` | `product_code, required_docs` | 3 |
| `documents` | `doc_id, case_id` | 643 |

Product codes are `PL`, `BL`, and `GL`. The allowed case statuses are
`approved`, `rejected`, `escalated`, and `open`. Dates use ISO 8601.
`required_docs` and `reason_codes` are comma-separated text in SQLite.
The baseline generator uses seed 42. To reproduce the full dataset in a
separate workspace, copy the generator modules and run these commands where
`data/kosh_finance.db` and generated documents are absent.

```powershell
uv run python -m data.generate_data
uv run python -m data.eval_fixtures
```

The baseline generator refuses to overwrite an existing database. The
evaluation installer adds its dedicated records and documents idempotently and
raises on conflicting rows or files. The deliberate file failure in
`EVAL18` explains the difference between the document row and file counts.

SQLite connections are read-only and queries bind identifiers as parameters.
Document paths use validated filename components. The store verifies the
resolved path matches the expected file and rejects symbolic links. The
classifier limits reads to IDs returned for the current case and checks that
returned documents match those IDs.

The document store detects full Aadhaar numbers before redaction and returns a
trusted Boolean for K07. The redactor handles contiguous digits and three
four-digit groups with common spacing, hyphen, or dot variants, including
Unicode decimal digits. It also discards Aadhaar-shaped values in numeric fields
and rejects sensitive source IDs so a redacted label never stands in for a real
citation. Treating any matching number as sensitive can suppress legitimate
12-digit values. Keep the source database and documents under trusted filesystem
permissions.

The classifier gets document text only in the final, tool-free classification
request. The extractor reads sanitized evidence without tools. Tool-enabled
turns build their request from the app's validated case state. Classifier and extractor
prompts mark document contents as untrusted, and application checks constrain
tool scope and evidence IDs. Model-based interpretation of untrusted text can
still make mistakes, so extraction quality is measured separately from rule
enforcement.

MCP responses and CLI diagnostics omit raw SDK errors. Stdio subprocesses
receive the data paths without the model credentials. Graph and model calls
disable external LangSmith tracing, and local JSONL traces redact recursively.
The generated `out/` directory is ignored by Git.

## Batch CLI

From `section_a/`, pass a UTF-8 JSONL file and an output directory.

```powershell
uv run python -m app.run --input cases.jsonl --output out/
```

With the environment active, the evaluator can invoke
`python -m app.run --input cases.jsonl --output out/` directly.

Each input line has this shape.

```json
{"case_id":"C0001","input":{"text":"Verify this loan application","as_of":"2026-12-01T10:00:00+05:30"}}
```

The CLI writes `out/results.jsonl` with one record per input line, in order.
Each record contains `case_id`, `status`, `final_answer`, and `citations`.
An answered result includes `decision`, `reason_codes`, `doc_types`,
`extracted`, `missing_docs`, and `officer_note`. The `extracted` object
contains `name`, `dob` in YYYY-MM-DD format, and `monthly_income_inr`.
The officer note is capped at 100 words. Citations identify actual sources
such as a document ID or `cases:C0001`.

The CLI also writes `out/traces/<case_id>.jsonl`. Each trace step contains
`step`, `agent`, `event`, `tool`, `args`, `status`, and `latency_ms`.
The event vocabulary is `plan`, `delegate`, `tool_call`, `tool_result`,
`final`, and `error`.

Successful tool results record `args.source_ids` for records retrieved
from the document, case, applicant, and product stores. Discovery records the
listed document IDs separately. This lets the evaluator check final citations
against successful retrievals. The final answered trace records `llm_calls`
for the full case.

Malformed rows, including invalid UTF-8 or a supplied invalid `as_of`, get an
abstention. If the row has no usable case ID or repeats one already used in the
same batch, the CLI assigns an `invalid-line-<line number>-row-<suffix>` ID for
its result and trace. Case IDs must be safe filenames on Windows and must keep
full Aadhaar numbers out of filenames. A valid request with blank text gets
`needs_clarification`. Omit `as_of` to use the current time.

The batch reuses one MCP session while each case gets a fresh budget. The
runner replaces the result file once it finishes processing the inputs.
Per-case abstentions leave the exit code at 0. File access, model
configuration, or MCP startup failures can end the batch with exit code 1.

## Evaluation and measured results

| Check | Observed result |
| --- | --- |
| Offline test suite | 81 passed |
| Live batch CLI | Malformed row abstained, `C0001` approved with six citations, and blank request asked for clarification. All three results had matching traces. |
| Live redaction and citations | A temporary synthetic Aadhaar fixture produced a K07 rejection in nine model calls. All six citations appeared in successful tool results. The raw number was absent from the result and trace. |
| Case failure and recovery over MCP stdio | A missing file and an unknown case each abstained after one retry. The next case approved in the same MCP session. |
| Live classification and extraction | One case each in English, Hindi, and Hinglish passed in four model calls per case |
| Live classifier, extractor, and verifier for `C0001` | Approved with zero reason codes and six citations in six model calls, two used by the verifier |
| Live orchestrator planner | A Hinglish verification request and an ambiguous English request routed correctly in one model call each |
| Live compiled graph for `C0001` | All four agents ran. The graph approved with zero reason codes and six citations in eight model calls. |

[`data/eval_cases.jsonl`](data/eval_cases.jsonl) contains exactly 20 CLI
requests. [`data/eval_expected.jsonl`](data/eval_expected.jsonl) contains
independently authored structured answers, source IDs, agents, and acceptable
tool choices. Each nested tool list is an alternative group. One matching
attempt in each group satisfies the expected tool selection. The failure cases
additionally identify the tools expected to exhaust their retry. Officer-note
wording and clarification phrasing can vary.

| Cases | Coverage |
| --- | --- |
| `EVAL01`–`EVAL04` | English, Hindi, and Hinglish, income at three times EMI, and a missing required salary slip |
| `EVAL05`–`EVAL08` | A rejection at 60 days and just beyond it, plus address proofs at 90 and 91 days |
| `EVAL09`–`EVAL12` | DOB conflict, low income, name mismatch, and a full synthetic identifier in an ID document |
| `EVAL13`–`EVAL16` | Multiple escalations, all seven codes with rejection precedence, name similarity of exactly 0.85, and a multilingual business loan |
| `EVAL17`–`EVAL20` | Unknown case, persistent missing-file failure, ambiguous request, and an address proof with no issue date |

The expected outcome mix is 16 answered, three abstained, and one clarification.
The offline fixture tests confirm the deterministic rule outcomes against the
authored expectations and reproduce the committed document bytes.

From `section_a/` with the Python 3.11 environment active, run the evaluation
with the configured model. With the uv-managed environment, `uv run make eval`
also runs the target in that environment.

```powershell
make eval
```

This writes `eval/results.json` with per-case results and the metric counts.
Each run writes fresh CLI results and traces in a separate directory under
`out/eval/`. Requests are spaced by at least 3.5 seconds by default. The
runner also uses token quota and retry timing headers when available to delay
the next request. It records provider HTTP error counts. The direct command
`python -m eval.run --request-interval 3` sets a different
minimum interval. Model retries remain disabled. [Groq rate-limit documentation](https://console.groq.com/docs/rate-limits)

| Metric | Calculation |
| --- | --- |
| Answer accuracy | Cases with the expected status and outcome divided by all 20. Answered cases must match the decision, reason codes, document types, extracted fields, and missing documents, with a nonempty officer note of at most 100 words. Abstentions require the expected failure category and a reason. Clarifications require a question. |
| Correct abstained answers | Correct expected abstentions divided by the three expected abstentions. The report also counts unexpected abstentions separately. |
| Sub-agent accuracy | Cases whose trace contains exactly the expected set of specialist delegations divided by all 20. |
| Tool-choice accuracy | Cases whose trace meets every expected alternative group and contains only allowed tool choices divided by all 20. Expected tool failures require the retry and exhaustion events. The clarification case expects an empty set of tools. |
| Citation accuracy | Cases whose returned IDs match the expected citation set, without duplicates, and are supported by successful retrievals in the trace divided by all 20. |

Each metric reports the correct count, denominator, and fraction. The per-case
report records mismatched answer fields and the observed agents and tool choices
so a correct answer can be distinguished from an execution or grounding error.

### Measured Groq evaluation

| Metric | Live run with `openai/gpt-oss-120b` |
| --- | ---: |
| Answer accuracy | 20/20 (100%) |
| Correct abstained answers | 3/3 (100%) |
| Sub-agent accuracy | 20/20 (100%) |
| Tool-choice accuracy | 20/20 (100%) |
| Citation accuracy | 20/20 (100%) |

The run used 132 model calls in 468.5 seconds, with a maximum of eight per case.
It recovered from five HTTP 400 tool-call errors within the case budgets. All
three intended abstentions and the clarification matched the expected outcomes,
and the run produced zero unexpected abstentions. The complete per-case report
is in [`eval/results.json`](eval/results.json).

For the same provider and model, set `LLM_BASE_URL` to
`https://api.groq.com/openai/v1`, set `LLM_MODEL` to `openai/gpt-oss-120b`,
and supply your own `LLM_API_KEY` before running `make eval`.

## Design decisions and production trade-offs

- **LangGraph, CrewAI, and Google ADK.** LangGraph was selected for explicit
  shared-state nodes and conditional routing, which fit the verification and
  early-exit paths and make transitions testable. CrewAI offers role-based
  Crews with event-driven Flows. Google ADK offers graph workflows and
  sequential, parallel, and loop agents. LangGraph's lower-level API gives
  this project direct control over handoffs and the budget while requiring
  explicit graph wiring. Production could add checkpoints with retention
  controls for resuming cases. [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) ·
  [CrewAI Flows](https://docs.crewai.com/en/concepts/flows) ·
  [Google ADK workflows](https://adk.dev/agents/workflow-agents/)
- **MCP and direct function calls.** Direct Python calls would avoid subprocess
  and serialization overhead. MCP meets the stdio requirement and supplies
  discoverable schemas so tool definitions stay with their servers. Batch
  retrieval reduces model turns, and production integrations could add
  authenticated access and per-case authorization.
- **Deterministic policy and LLM judgment.** Models interpret requests, pick
  tools, and read unstructured text. Python applies thresholds and verdict
  precedence consistently. The outcome still depends on extraction quality.
  Production could add evidence-span validation and route low-confidence
  extractions to manual review.
- **Provider-independent integration.** LangChain's ChatOpenAI client uses
  the configured endpoint and model. Groq is the development provider. Tool
  support, response formats, and model context limits vary across endpoints.
  A production compatibility suite could test those behaviors before changing
  providers or models.
- **Shared state, tracing, and budget.** Typed state carries source IDs and
  structured results across handoffs. JSONL traces support local review and
  scoring without a tracing service. The 10-call limit controls case cost.
  Large bundles or models that require extra corrections can exhaust it.
  Production could add document-size limits, trace retention, and latency
  and budget alerts.
