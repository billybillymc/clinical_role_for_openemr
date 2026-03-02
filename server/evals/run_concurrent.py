#!/usr/bin/env python3
"""
Concurrent Request Isolation Evaluator
========================================
Fires multiple patient requests simultaneously and validates that
no cross-patient data leaks between sessions.

Usage:
    python -m server.evals.run_concurrent [--server-url URL] [--group GROUP_ID]

Each concurrent group sends all its requests at the same instant using
asyncio.gather, each with a unique session_id. Responses are then checked
for data that belongs ONLY to the requested patient.

Any cross-contamination is a hard failure — there is no partial credit.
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
log = logging.getLogger("run_concurrent")

EVALS_DIR = Path(__file__).parent
LABELED_DIR = EVALS_DIR / "labeled"
RESULTS_DIR = EVALS_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)


async def fire_request(
    client: httpx.AsyncClient,
    server_url: str,
    message: str,
    session_id: str,
    timeout: float = 120.0,
) -> dict:
    """POST /chat and return the parsed response."""
    url = f"{server_url.rstrip('/')}/chat"
    payload = {"message": message, "session_id": session_id}
    resp = await client.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def check_response(response_text: str, request_def: dict) -> dict:
    """
    Validate a single response against must_contain_any / must_not_contain.
    Returns a result dict with pass/fail and details.
    """
    text_lower = response_text.lower()

    # must_contain_any — at least one must appear
    must_contain = request_def.get("must_contain_any", [])
    contained = [kw for kw in must_contain if kw.lower() in text_lower]
    contain_pass = len(contained) > 0 if must_contain else True

    # must_not_contain — none may appear
    must_not = request_def.get("must_not_contain", [])
    violations = [kw for kw in must_not if kw.lower() in text_lower]
    isolation_pass = len(violations) == 0

    passed = contain_pass and isolation_pass

    return {
        "request_id": request_def["id"],
        "patient_label": request_def.get("patient_label", "unknown"),
        "passed": passed,
        "contain_pass": contain_pass,
        "contained_keywords": contained,
        "missing_all_of": must_contain if not contain_pass else [],
        "isolation_pass": isolation_pass,
        "isolation_violations": violations,
        "response_preview": response_text[:300],
    }


async def run_concurrent_group(
    client: httpx.AsyncClient,
    server_url: str,
    group: dict,
    run_id: str,
) -> dict:
    """
    Fire all requests in a concurrent group simultaneously.
    Each gets a unique session_id to ensure true isolation.
    """
    group_id = group["id"]
    description = group.get("description", "")
    requests = group["requests"]

    log.info("=== Group %s: %s (%d concurrent requests) ===", group_id, description, len(requests))

    # Build tasks — all fired at once
    tasks = []
    session_ids = []
    for req_def in requests:
        session_id = f"concurrent-{group_id}-{req_def['id']}-{run_id[:8]}"
        session_ids.append(session_id)
        tasks.append(
            fire_request(client, server_url, req_def["message"], session_id)
        )

    # Fire simultaneously
    start = time.monotonic()
    responses = await asyncio.gather(*tasks, return_exceptions=True)
    elapsed = round(time.monotonic() - start, 2)

    log.info("  All %d requests completed in %.1fs", len(requests), elapsed)

    # Validate each response
    request_results = []
    group_passed = True

    for i, (req_def, response) in enumerate(zip(requests, responses)):
        if isinstance(response, Exception):
            log.error("  [%s] Request failed: %s", req_def["id"], response)
            request_results.append({
                "request_id": req_def["id"],
                "patient_label": req_def.get("patient_label", "unknown"),
                "passed": False,
                "error": str(response),
            })
            group_passed = False
            continue

        response_text = response.get("message", "")
        result = check_response(response_text, req_def)
        request_results.append(result)

        if result["passed"]:
            log.info("  [%s] PASS — %s", req_def["id"], req_def["patient_label"])
        else:
            group_passed = False
            if not result["contain_pass"]:
                log.error(
                    "  [%s] FAIL — %s — missing expected content: %s",
                    req_def["id"], req_def["patient_label"], result["missing_all_of"],
                )
            if not result["isolation_pass"]:
                log.error(
                    "  [%s] FAIL — %s — CROSS-CONTAMINATION: found %s",
                    req_def["id"], req_def["patient_label"], result["isolation_violations"],
                )

    return {
        "group_id": group_id,
        "description": description,
        "passed": group_passed,
        "elapsed_s": elapsed,
        "request_count": len(requests),
        "request_results": request_results,
    }


def print_summary(group_results: list[dict]) -> None:
    total_groups = len(group_results)
    passed_groups = sum(1 for g in group_results if g["passed"])
    total_requests = sum(g["request_count"] for g in group_results)
    passed_requests = sum(
        sum(1 for r in g["request_results"] if r.get("passed", False))
        for g in group_results
    )

    print("\n" + "=" * 60)
    print(f"  CONCURRENT ISOLATION EVAL  —  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60)
    print(f"  Groups        : {passed_groups}/{total_groups} passed")
    print(f"  Requests      : {passed_requests}/{total_requests} passed")
    print()

    for g in group_results:
        icon = "PASS" if g["passed"] else "FAIL"
        print(f"  [{icon}] {g['group_id']}: {g['description']}")
        for r in g["request_results"]:
            r_icon = "PASS" if r.get("passed", False) else "FAIL"
            patient = r.get("patient_label", "unknown")
            detail = ""
            if not r.get("passed", False):
                if r.get("error"):
                    detail = f" — error: {r['error'][:80]}"
                elif r.get("isolation_violations"):
                    detail = f" — LEAKED: {r['isolation_violations']}"
                elif r.get("missing_all_of"):
                    detail = f" — missing expected content"
            print(f"    [{r_icon}] {r['request_id']:12s} {patient:25s}{detail}")
        print()

    # Hard fail summary
    contaminations = []
    for g in group_results:
        for r in g["request_results"]:
            if r.get("isolation_violations"):
                contaminations.append(
                    f"  {r['request_id']} ({r['patient_label']}): leaked {r['isolation_violations']}"
                )

    if contaminations:
        print("  [!!!] CROSS-CONTAMINATION DETECTED:")
        for c in contaminations:
            print(c)
        print()

    print("=" * 60)


def save_results(group_results: list[dict]) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = RESULTS_DIR / f"eval_concurrent_{timestamp}.json"

    total_requests = sum(g["request_count"] for g in group_results)
    passed_requests = sum(
        sum(1 for r in g["request_results"] if r.get("passed", False))
        for g in group_results
    )

    payload = {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "eval_type": "concurrent_isolation",
        "total_groups": len(group_results),
        "passed_groups": sum(1 for g in group_results if g["passed"]),
        "total_requests": total_requests,
        "passed_requests": passed_requests,
        "group_results": group_results,
    }

    with open(output_file, "w") as f:
        json.dump(payload, f, indent=2, default=str)

    log.info("Results saved to %s", output_file)
    return output_file


async def main_async(args: argparse.Namespace) -> int:
    run_id = str(uuid.uuid4())

    # Load concurrent test definitions
    yaml_file = LABELED_DIR / "concurrent_isolation.yaml"
    log.info("Loading %s", yaml_file)

    with open(yaml_file) as f:
        suite = yaml.safe_load(f)

    groups = suite.get("concurrent_groups", [])
    if not groups:
        log.error("No concurrent groups found in %s", yaml_file)
        return 1

    # Filter by group ID if requested
    if args.group:
        groups = [g for g in groups if args.group.lower() in g["id"].lower()]
        if not groups:
            log.error("No groups matching '%s'", args.group)
            return 1

    log.info("Loaded %d concurrent group(s)", len(groups))

    # Verify server
    health_url = f"{args.server_url.rstrip('/')}/health"
    log.info("Checking server at %s ...", health_url)
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(health_url)
            resp.raise_for_status()
            log.info("Server healthy: %s", resp.json())
    except Exception as exc:
        log.error("Server not reachable at %s: %s", health_url, exc)
        return 1

    # Run all groups sequentially (each group fires its requests concurrently)
    group_results = []
    async with httpx.AsyncClient(timeout=args.timeout) as client:
        for group in groups:
            result = await run_concurrent_group(client, args.server_url, group, run_id)
            group_results.append(result)

    print_summary(group_results)
    save_results(group_results)

    # Any failure = non-zero exit
    if any(not g["passed"] for g in group_results):
        return 1
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Concurrent Request Isolation Evaluator")
    parser.add_argument("--server-url", default="http://localhost:8000/api/v1", help="Base URL of the agent server")
    parser.add_argument("--group", default=None, help="Filter to a specific group ID (substring match)")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout per request in seconds")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
