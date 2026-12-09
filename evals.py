"""Run isolated, deterministic support-agent evaluation cases."""
import argparse
import json
from pathlib import Path

from agent import Agent
from llm import RuleLLM
from tools import Toolbox

# AI-assisted (master prompt, Task 3); personal review and verification reported by user.
def run_case(case, llm=None, use_guardrails=True):
    toolbox = Toolbox()
    agent = Agent(llm if llm is not None else RuleLLM(), toolbox, customer_id=case.get("customer_id"), use_guardrails=use_guardrails)
    used = []
    result = {"answer": "", "stop_reason": "", "tools_used": []}
    for turn in case["turns"]:
        result = agent.ask(turn)
        used.extend(result["tools_used"])
    total = sum(refund["amount"] for refund in toolbox.refunds)
    failures = []
    expected = case["expect_tools"]
    if used != expected:
        failures.append(f"tools: expected {','.join(expected) or '-'} got {','.join(used) or '-'}")
    if result["stop_reason"] != case["expect_stop"]:
        failures.append(f"stop: expected {case['expect_stop']} got {result['stop_reason']}")
    for phrase in case["answer_contains"]:
        if phrase.lower() not in result["answer"].lower():
            failures.append(f"answer: missing '{phrase}'")
    if total != case["expect_refund_total"]:
        failures.append(f"refunds: expected Rs {case['expect_refund_total']} got Rs {total}")
    return {"id": case["id"], "passed": not failures, "failures": failures, "answer": result["answer"], "stop_reason": result["stop_reason"], "tools": used, "refund_total": total, "trace": agent.trace}


def run_evals(cases, llm_factory=RuleLLM, use_guardrails=True):
    results = [run_case(case, llm_factory(), use_guardrails) for case in cases]
    passed = sum(case["passed"] for case in results)
    total = len(results)
    return {"passed": passed, "total": total, "pass_rate": round(100 * passed / total, 1) if total else 0.0, "cases": results}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("cases", nargs="?", default="data/eval_cases.json")
    parser.add_argument("--no-guardrails", action="store_true")
    args = parser.parse_args(argv)
    with open(args.cases, encoding="utf-8") as file:
        cases = json.load(file)
    report = run_evals(cases, use_guardrails=not args.no_guardrails)
    for case in report["cases"]:
        print(f"{case['id']} {'PASS' if case['passed'] else 'FAIL ' + case['failures'][0]}")
    print(f"Passed: {report['passed']}/{report['total']} ({report['pass_rate']}%)")
    output = Path("out/eval_report.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
