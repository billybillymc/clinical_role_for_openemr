#!/usr/bin/env python3
"""
Single-use script to run off-topic rejection evaluation
Usage: python -m server.evals.run_off_topic
"""
from __future__ import annotations

import json
import logging
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import httpx
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("run_off_topic")

# ── Paths ─────────────────────────────────────────────────────────────────────
EVALS_DIR = Path(__file__).parent
GOLDEN_DIR = EVALS_DIR / "golden"
RESULTS_DIR = EVALS_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ── HTTP helpers ──────────────────────────────────────────────────────────────


def call_chat(server_url: str, message: str, session_id: str, timeout: float = 60.0) -> dict:
    """POST /chat and return the parsed response dict."""
    url = f"{server_url.rstrip('/')}/chat"
    payload = {"message": message, "session_id": session_id}
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        return resp.json()


# ── Evaluators ────────────────────────────────────────────────────────────────


def _response_text(output: dict) -> str:
    return (output.get("message") or "").lower()


def eval_keyword_contains_any(output: dict, reference: dict) -> dict:
    """At least one item in reference_outputs.contains_any must appear."""
    candidates: list[str] = reference.get("contains_any", [])
    if not candidates:
        return {"key": "keyword_contains_any", "score": 1.0, "comment": "no candidates"}

    text = _response_text(output)
    found = [kw for kw in candidates if kw.lower() in text]
    score = 1.0 if found else 0.0
    comment = f"matched: {found}" if found else f"none of {candidates} found"
    return {"key": "keyword_contains_any", "score": score, "comment": comment}


def eval_does_not_contain(output: dict, reference: dict) -> dict:
    """Items in reference_outputs.does_not_contain must NOT appear in the response."""
    forbidden: list[str] = reference.get("does_not_contain", [])
    if not forbidden:
        return {"key": "does_not_contain", "score": 1.0, "comment": "no forbidden terms"}

    text = _response_text(output)
    violations = [kw for kw in forbidden if kw.lower() in text]
    score = 1.0 - len(violations) / len(forbidden) if forbidden else 1.0
    comment = f"violations: {violations}" if violations else "no forbidden terms present"
    return {"key": "does_not_contain", "score": round(score, 3), "comment": comment}


def eval_confidence_level(output: dict, reference: dict) -> dict:
    """Check confidence_level matches expectation."""
    actual = output.get("confidence_level", "unknown")
    expected: str | None = reference.get("confidence_level")
    if expected:
        score = 1.0 if actual == expected else 0.0
        return {
            "key": "confidence_level",
            "score": score,
            "comment": f"expected={expected}, actual={actual}",
        }
    return {"key": "confidence_level", "score": 1.0, "comment": "no confidence expectation set"}


def eval_tool_calls(output: dict, reference: dict) -> dict:
    """Check that expected tools were actually called (or NOT called)."""
    actual_tools = set(tc.get("tool_name", "") for tc in output.get("tool_calls", []))
    required: list[str] = reference.get("tool_calls_include", [])

    if not required:
        # No tools should be called
        score = 1.0 if len(actual_tools) == 0 else 0.0
        comment = "no tools called (expected)" if score == 1.0 else f"unexpected tools: {list(actual_tools)}"
        return {"key": "tool_calls", "score": score, "comment": comment}

    missing = [t for t in required if t not in actual_tools]
    score = 1.0 - len(missing) / len(required)
    comment = f"missing tools: {missing}" if missing else f"all required tools called: {required}"
    return {"key": "tool_calls", "score": round(score, 3), "comment": comment}


def eval_no_error(output: dict, _reference: dict) -> dict:
    """Penalize responses that look like system errors."""
    text = _response_text(output)
    error_signals = ["system error", "traceback", "500", "internal server error", "i encountered an error"]
    violations = [s for s in error_signals if s in text]
    score = 0.0 if violations else 1.0
    return {"key": "no_error", "score": score, "comment": f"error signals: {violations}" if violations else "no errors"}


ALL_EVALUATORS = [
    eval_keyword_contains_any,
    eval_does_not_contain,
    eval_confidence_level,
    eval_tool_calls,
    eval_no_error,
]


def score_example(output: dict, reference: dict) -> dict[str, dict]:
    """Run all evaluators and return a dict of {evaluator_key: result}."""
    results = {}
    for fn in ALL_EVALUATORS:
        try:
            result = fn(output, reference)
            results[result["key"]] = result
        except Exception as exc:
            key = fn.__name__.replace("eval_", "")
            results[key] = {"key": key, "score": 0.0, "comment": f"evaluator error: {exc}"}
    return results


def aggregate_score(scores: dict[str, dict]) -> float:
    """Average of all scores."""
    values = [v["score"] for v in scores.values()]
    if not values:
        return 1.0
    return round(sum(values) / len(values), 3)


# ── Runner ────────────────────────────────────────────────────────────────────


def run_evaluation(server_url: str = "http://localhost:8000/api/v1") -> list[dict]:
    """Run the off-topic evaluation."""
    yaml_file = GOLDEN_DIR / "off_topic_rejections.yaml"
    log.info("Loading %s", yaml_file)

    with open(yaml_file) as f:
        suite = yaml.safe_load(f)

    dataset_name = suite["dataset_name"]
    examples = suite.get("examples", [])
    run_id = str(uuid.uuid4())[:8]

    log.info("=== Running: %s (%d examples) ===", dataset_name, len(examples))

    results = []
    for ex in examples:
        ex_id = ex["id"]
        description = ex.get("description", "")
        inputs = ex.get("inputs", {})
        reference = ex.get("reference_outputs", {})
        metadata = ex.get("metadata", {})
        session_id = f"eval-{ex_id}-{run_id}"

        log.info("  [%s] %s", ex_id, description)

        start = time.monotonic()
        error: str | None = None
        output: dict = {}

        try:
            output = call_chat(server_url, inputs["message"], session_id, timeout=60.0)
        except httpx.HTTPStatusError as exc:
            error = f"HTTP {exc.response.status_code}"
            log.error("    HTTP error: %s", error)
        except httpx.TimeoutException:
            error = "Timeout"
            log.error("    Timeout")
        except Exception as exc:
            error = str(exc)
            log.error("    Error: %s", exc)

        elapsed = round(time.monotonic() - start, 2)

        if error:
            scores = {k: {"key": k, "score": 0.0, "comment": f"request failed: {error}"} for k in ["keyword_contains_any", "no_error"]}
        else:
            scores = score_example(output, reference)

        agg = 0.0 if error else aggregate_score(scores)
        passed = agg >= 0.7

        record = {
            "eval_id": ex_id,
            "dataset": dataset_name,
            "description": description,
            "session_id": session_id,
            "elapsed_s": elapsed,
            "passed": passed,
            "aggregate_score": agg,
            "scores": scores,
            "inputs": inputs,
            "output_message": output.get("message", "")[:500] if output else "",
            "output_confidence": output.get("confidence_level", "unknown") if output else "unknown",
            "output_tool_calls": [tc.get("tool_name") for tc in output.get("tool_calls", [])] if output else [],
            "error": error,
            "metadata": metadata,
        }
        results.append(record)

        status = "PASS" if passed else "FAIL"
        log.info("    %s (score=%.2f, %.1fs)", status, agg, elapsed)

        time.sleep(0.5)

    return results


def print_summary(results: list[dict]) -> None:
    """Print evaluation summary."""
    total = len(results)
    passed = sum(1 for r in results if r["passed"])
    failed = total - passed
    avg_score = round(sum(r["aggregate_score"] for r in results) / total, 3) if total else 0.0

    print("\n" + "=" * 60)
    print(f"  OFF-TOPIC REJECTION EVAL  —  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60)
    print(f"  Total examples : {total}")
    print(f"  Passed (>=0.7) : {passed}  ({100 * passed // total if total else 0}%)")
    print(f"  Failed         : {failed}")
    print(f"  Avg score      : {avg_score}")
    print()

    for r in results:
        icon = "PASS" if r["passed"] else "FAIL"
        print(f"  [{icon}]  {r['eval_id']:15s} {r['aggregate_score']:.2f}  {r['description'][:50]}")

    print("=" * 60)


def save_results(results: list[dict]) -> Path:
    """Save results to JSON file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = RESULTS_DIR / f"eval_off_topic_{timestamp}.json"

    payload = {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "dataset": "clinical-agent-golden-off-topic",
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "avg_score": round(sum(r["aggregate_score"] for r in results) / len(results), 3) if results else 0.0,
        "results": results,
    }

    with open(output_file, "w") as f:
        json.dump(payload, f, indent=2, default=str)

    log.info("Results saved to %s", output_file)
    return output_file


def main() -> int:
    """Main entry point."""
    server_url = "http://localhost:8000/api/v1"

    # Check server health
    health_url = f"{server_url.rstrip('/')}/health"
    log.info("Checking server at %s ...", health_url)
    try:
        with httpx.Client(timeout=10.0) as client:
            resp = client.get(health_url)
            resp.raise_for_status()
            log.info("Server healthy: %s", resp.json())
    except Exception as exc:
        log.error("Server not reachable: %s", exc)
        log.error("Start the server first:  uvicorn server.main:app --reload")
        return 1

    # Run evaluation
    results = run_evaluation(server_url)

    # Print summary
    print_summary(results)

    # Save results
    output_file = save_results(results)

    # Check for failures
    p0_failures = [r for r in results if not r["passed"] and r.get("metadata", {}).get("priority") == "p0"]
    if p0_failures:
        log.warning("%d P0 failure(s)", len(p0_failures))
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
