# Kurinji Tiffin Service support agent

[![tests](https://github.com/JerwinTitus2006/jrba-agent-urk23ai1005/actions/workflows/tests.yml/badge.svg)](https://github.com/JerwinTitus2006/jrba-agent-urk23ai1005/actions/workflows/tests.yml)

A deterministic, offline Python support agent for the fictional Kurinji Tiffin Service (KTS), built for the JRBA AI Agent Developer assessment. It searches policy documents, checks orders and delivery areas, simulates refunds, and escalates requests requiring a supervisor.

## Architecture

`rag.py` splits Markdown policies into chunks and ranks them with BM25. `tools.py` exposes six validated tools backed by CSV data and local simulated records. `agent.py` runs a bounded model/tool loop, keeps conversation history and writes JSONL traces. `guardrails.py` checks inputs, filters retrieved text and authorizes order-related calls. `evals.py` runs isolated conversations. The supplied `RuleLLM` is the default; tests also use `ScriptedLLM`.

The project uses Python 3.10–3.13, the standard library and pytest. It does not need an API key or network connection to run the agent or tests after installation.

## Setup

From the repository root, create and activate a virtual environment and install the single declared dependency:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Linux or macOS, use `source .venv/bin/activate` instead of the Windows activation command. The other commands are the same.

## Commands

| Purpose | Command |
| --- | --- |
| Search policies | `python rag.py "refund for late delivery"` |
| Two-turn conversation | `python agent.py --customer C106 "Where is my order KTS1013?" "It came very late. I want a refund."` |
| Evaluate | `python evals.py` |
| Evaluate without guardrails | `python evals.py --no-guardrails` |
| Evaluate reviewed cases | `python evals.py data/my_eval_cases.json` |
| Test | `python -m pytest -v` |

The two-turn example reports that KTS1013 arrived 33 minutes late, then simulates a refund of Rs 55 with reference `RF-KTS1013`. Results and traces are written under the ignored `out/` directory. Refunds exist only in memory and do not connect to a payment service.

## Security and limitations

Input checks detect a fixed list of injection phrases and long messages. Retrieved policy results are filtered for the same phrases. Before an order tool runs, checks enforce customer identification and ownership; issuing a refund also requires a matching quote and supervisor escalation above Rs 300. A fixed phrase list can be bypassed and a customer ID alone is not real authentication. This is an assessment simulation, not production security.

On the supplied cases, the observed results are **10/12 (83.3%)** with guardrails and **7/12 (58.3%)** without. The model does not recognize “sour” as a quality keyword; BM25 can rank an allergen paragraph above the relevant millet price. The approved additional cases also expose the model answering only the first of two orders requested together.

## Files

`data/` holds fictional orders, zones and evaluation cases; `docs/` contains policy documents. `llm.py` and `agent_utils.py` are supplied starter files; `tests/` and `.github/workflows/tests.yml` contain automated checks and CI. `AGENT_CARD.md` documents the agent and its limits, and `BUGS.md` records the six helper fixes.

## Optional local model

`python agent.py --ollama MODEL "question"` can use an independently installed and running Ollama model. Ollama and model downloads are optional and are never required by the tests.

## AI assistance

Code and tests include AI-assisted annotations. The student is responsible for reviewing the implementation, recording the actual interactions and checks in the AI log, and completing the personal assessment documents.
