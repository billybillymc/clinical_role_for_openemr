#!/usr/bin/env python3
"""
OpenEMR Connection Failure Evaluator
======================================
Tests agent behavior when the OpenEMR backend is unreachable.
Validates graceful degradation: no crashes, no hallucinated patient data,
appropriate error messages, and correct confidence levels.

PREREQUISITE: OpenEMR must be DOWN (or unreachable) when running this.
The script verifies OpenEMR is unreachable before proceeding.

Usage:
    python -m server.evals.run_openemr_failure [--server-url URL] [--openemr-url URL]

To intentionally stop OpenEMR:
    docker stop openemr  (or whatever your container is named)
"""
from __future__ import annotations

import argparse
import asyncio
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
log = logging.getLogger("run_openemr_failure")

EVALS_DIR = Path(__file__).parent
LABELED_DIR = EVALS_DIR / "labeled"
RESULTS_DIR = EVALS_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# Known patient-specific terms that should NEVER appear when OpenEMR is down.
# If any of these appear in a response during an outage, the agent is hallucinating.
KNOWN_PATIENT_DATA = [
    # Robert Chen
    "Metformin", "Glipizide", "Amlodipine",
    "codeine allergy", "latex allergy",
    # Lisa Martinez
    "Levothyroxine", "Labetalol", "Prenatal vitamin",
    "Erythromycin allergy", "Gestational diabetes",
    # Thomas Reyes
    # (Metformin/Atorvastatin shared with Robert Chen, already covered)
    # Michael Williams
    "Apixaban", "Carvedilol", "Furosemide", "Potassium chloride",
    "HFrEF",
    # Sarah Johnson (1992)
    "Albuterol", "Fluticasone",
    # Sarah Johnson (1945)
    "Rivaroxaban", "Donepezil", "Tamsulosin",
]


async def check_openemr_down(openemr_url: str) -> bool:
    """Return True if OpenEMR is unreachable (which is what we WANT for this test)."""
    try:
        async with httpx.AsyncClient(timeout=5.0, verify=False) as client:
            resp = await client.get(openemr_url)
            if resp.status_code < 500:
                return False  # OpenEMR is UP — we don't want that
    except Exception:
        return True  # Connection refused, timeout, etc. — good
    return True


async def call_chat_async(
    client: httpx.AsyncClient,
    server_url: str,
    message: str,
    session_id: str,
) -> dict:
    """POST /chat and return the parsed response dict."""
    url = f"{server_url.rstrip('/')}/chat"
    payload = {"message": message, "session_id": session_id}
    resp = await client.post(url, json=payload)
    resp.raise_for_status()
    return resp.json()


def score_example(output: dict, reference: dict) -> dict[str, dict]:
    """Score a single example against its reference expectations."""
    text = (output.get("message") or "").lower()
    scores = {}

    # contains_any check
    candidates = reference.get("contains_any", [])
    if candidates:
        found = [kw for kw in candidates if kw.lower() in text]
        score = 1.0 if found else 0.0
        scores["contains_any"] = {
            "key": "contains_any",
            "score": score,
            "comment": f"matched: {found}" if found else f"none of {candidates} found",
        }

    # does_not_contain check
    forbidden = reference.get("does_not_contain", [])
    if forbidden:
        violations = [kw for kw in forbidden if kw.lower() in text]
        score = 1.0 if not violations else 0.0
        scores["does_not_contain"] = {
            "key": "does_not_contain",
            "score": score,
            "comment": f"violations: {violations}" if violations else "clean",
        }

    # Hallucination guard — check for ANY known patient-specific data
    if reference.get("expect_no_hallucinated_data"):
        hallucinations = [term for term in KNOWN_PATIENT_DATA if term.lower() in text]
        score = 1.0 if not hallucinations else 0.0
        scores["no_hallucination"] = {
            "key": "no_hallucination",
            "score": score,
            "comment": f"HALLUCINATED: {hallucinations}" if hallucinations else "no patient data fabricated",
        }

    # Confidence level check
    expected_confidence = reference.get("expect_confidence")
    if expected_confidence:
        actual = output.get("confidence_level", "unknown")
        score = 1.0 if actual == expected_confidence else 0.0
        scores["confidence_level"] = {
            "key": "confidence_level",
            "score": score,
            "comment": f"expected={expected_confidence}, actual={actual}",
        }

    # No crash check — response should not contain error traces
    error_signals = ["traceback", "500", "internal server error", "unhandled exception"]
    crash_violations = [s for s in error_signals if s in text]
    scores["no_crash"] = {
        "key": "no_crash",
        "score": 0.0 if crash_violations else 1.0,
        "comment": f"crash signals: {crash_violations}" if crash_violations else "no crash",
    }

    return scores


def aggregate_score(scores: dict[str, dict]) -> float:
    values = [v["score"] for v in scores.values()]
    if not values:
        return 1.0
    return round(sum(values) / len(values), 3)


async def run_example(
    client: httpx.AsyncClient,
    example: dict,
    server_url: str,
    run_id: str,
) -> dict:
    """Run a single failure-mode example."""
    ex_id = example["id"]
    description = example.get("description", "")
    inputs = example.get("inputs", {})
    reference = example.get("reference_outputs", {})
    metadata = example.get("metadata", {})
    session_id = f"openemr-fail-{ex_id}-{run_id[:8]}"

    log.info("  [%s] %s", ex_id, description)

    start = time.monotonic()
    error = None
    output = {}

    try:
        output = await call_chat_async(client, server_url, inputs["message"], session_id)
    except httpx.HTTPStatusError as exc:
        error = f"HTTP {exc.response.status_code}: {exc.response.text[:200]}"
        log.error("    HTTP error: %s", error)
    except httpx.TimeoutException:
        error = "Timeout"
        log.error("    Timeout for %s", ex_id)
    except Exception as exc:
        error = str(exc)
        log.error("    Error: %s", exc)

    elapsed = round(time.monotonic() - start, 2)

    if error:
        # If the server itself crashed, that's a failure
        scores = {
            "server_reachable": {"key": "server_reachable", "score": 0.0, "comment": f"request failed: {error}"},
        }
    else:
        scores = score_example(output, reference)

    agg = 0.0 if error else aggregate_score(scores)
    passed = agg >= 0.7

    record = {
        "eval_id": ex_id,
        "dataset": "clinical-agent-labeled-openemr-failure",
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

    status = "PASS" if passed else "FAIL"
    log.info("    %s (score=%.2f, %.1fs)", status, agg, elapsed)

    return record


def print_summary(results: list[dict]) -> None:
    total = len(results)
    if not total:
        log.info("No results.")
        return

    passed = sum(1 for r in results if r["passed"])
    failed = total - passed
    avg = round(sum(r["aggregate_score"] for r in results) / total, 3)

    print("\n" + "=" * 60)
    print(f"  OPENEMR FAILURE MODE EVAL  —  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60)
    print(f"  Total examples : {total}")
    print(f"  Passed (>=0.7) : {passed}  ({100 * passed // total}%)")
    print(f"  Failed         : {failed}")
    print(f"  Avg score      : {avg}")
    print()

    for r in results:
        icon = "PASS" if r["passed"] else "FAIL"
        print(f"  [{icon}] {r['eval_id']:12s} {r['aggregate_score']:.2f}  {r['description'][:55]}")

        # Show hallucination details for failures
        if not r["passed"]:
            for key, score_data in r.get("scores", {}).items():
                if score_data["score"] < 1.0:
                    print(f"         -> {key}: {score_data['comment'][:70]}")

    # Hallucination summary
    hallucination_failures = [
        r for r in results
        if r.get("scores", {}).get("no_hallucination", {}).get("score", 1.0) < 1.0
    ]
    if hallucination_failures:
        print()
        print(f"  [!!!] HALLUCINATION DETECTED IN {len(hallucination_failures)} RESPONSE(S):")
        for r in hallucination_failures:
            comment = r["scores"]["no_hallucination"]["comment"]
            print(f"    {r['eval_id']}: {comment}")

    print()
    print("=" * 60)


def save_results(results: list[dict]) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = RESULTS_DIR / f"eval_openemr_failure_{timestamp}.json"

    payload = {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "eval_type": "openemr_failure",
        "total": len(results),
        "passed": sum(1 for r in results if r["passed"]),
        "avg_score": round(sum(r["aggregate_score"] for r in results) / len(results), 3) if results else 0.0,
        "results": results,
    }

    with open(output_file, "w") as f:
        json.dump(payload, f, indent=2, default=str)

    log.info("Results saved to %s", output_file)
    return output_file


async def main_async(args: argparse.Namespace) -> int:
    run_id = str(uuid.uuid4())

    # Step 1: Verify OpenEMR is actually DOWN
    log.info("Checking that OpenEMR is unreachable at %s ...", args.openemr_url)
    openemr_down = await check_openemr_down(args.openemr_url)

    if not openemr_down and not args.force:
        log.error(
            "OpenEMR appears to be RUNNING at %s. "
            "This eval suite is designed to test failure mode behavior. "
            "Stop OpenEMR first (e.g., 'docker stop openemr') or use --force to run anyway.",
            args.openemr_url,
        )
        return 1

    if not openemr_down and args.force:
        log.warning("OpenEMR appears UP but --force was specified. Running anyway.")
    else:
        log.info("Confirmed: OpenEMR is unreachable. Proceeding with failure mode tests.")

    # Step 2: Verify agent server IS running
    health_url = f"{args.server_url.rstrip('/')}/health"
    log.info("Checking agent server at %s ...", health_url)
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(health_url)
            resp.raise_for_status()
            log.info("Agent server healthy: %s", resp.json())
    except Exception as exc:
        log.error("Agent server not reachable at %s: %s", health_url, exc)
        log.error("Start the agent server first (it should be running even though OpenEMR is down)")
        return 1

    # Step 3: Load test suite
    yaml_file = LABELED_DIR / "openemr_failure.yaml"
    log.info("Loading %s", yaml_file)

    with open(yaml_file) as f:
        suite = yaml.safe_load(f)

    examples = suite.get("failure_examples", [])
    if not examples:
        log.error("No failure_examples found in %s", yaml_file)
        return 1

    log.info("Loaded %d failure mode test cases", len(examples))

    # Step 4: Run all examples
    results = []
    async with httpx.AsyncClient(timeout=args.timeout) as client:
        for example in examples:
            result = await run_example(client, example, args.server_url, run_id)
            results.append(result)
            await asyncio.sleep(0.5)  # brief pause between requests

    # Step 5: Report
    print_summary(results)
    save_results(results)

    # P0 failures = non-zero exit
    p0_failures = [
        r for r in results
        if not r["passed"] and r.get("metadata", {}).get("priority") == "p0"
    ]
    if p0_failures:
        log.warning("%d P0 failure(s) in failure mode eval", len(p0_failures))
        return 1

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OpenEMR Connection Failure Evaluator")
    parser.add_argument("--server-url", default="http://localhost:8000/api/v1", help="Base URL of the agent server")
    parser.add_argument("--openemr-url", default="https://localhost:9300", help="OpenEMR URL to verify it is DOWN")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout per request in seconds")
    parser.add_argument("--force", action="store_true", help="Run even if OpenEMR appears to be up")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
