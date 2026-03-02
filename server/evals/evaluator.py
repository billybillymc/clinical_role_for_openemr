#!/usr/bin/env python3
"""
AgentForge Clinical Agent Evaluator
====================================
Runs golden-set and labeled-scenario evaluations against the agent HTTP endpoints.
Sends all runs + results to LangSmith and writes a JSON summary locally.

Usage:
    python -m server.evals.evaluator [OPTIONS]

Options:
    --server-url    Base URL of the running agent server (default: http://localhost:8000)
    --dataset       Filter to a specific dataset name (default: run all)
    --output-file   Path to write JSON results (default: server/evals/results/TIMESTAMP.json)
    --upload-only   Upload examples to LangSmith datasets without running evals
    --project       LangSmith project name (overrides LANGCHAIN_PROJECT env var)
    --timeout       HTTP timeout per call in seconds (default: 60)
    --no-langsmith  Disable LangSmith logging (local results only)
    --no-llm-judge  Disable LLM-as-judge (keyword-only rubric scoring)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

# LLM-as-judge (uses google.generativeai, installed as dependency of langchain-google-genai)
try:
    import google.generativeai as genai

    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False

# LangSmith
try:
    from langsmith import Client as LangSmithClient
    from langsmith import evaluate
    from langsmith.schemas import Dataset, Example

    LANGSMITH_AVAILABLE = True
except ImportError:
    LANGSMITH_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("evaluator")

# ── Paths ─────────────────────────────────────────────────────────────────────

EVALS_DIR = Path(__file__).parent
GOLDEN_DIR = EVALS_DIR / "golden"
LABELED_DIR = EVALS_DIR / "labeled"
RESULTS_DIR = EVALS_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)

# ── Helpers ───────────────────────────────────────────────────────────────────


def load_yaml_suite(directory: Path) -> list[dict]:
    """Load all YAML eval files from a directory. Returns list of file dicts.

    Skips files that have no 'examples' key (e.g. concurrent_isolation.yaml,
    openemr_failure.yaml) since those use custom runners.
    """
    suites = []
    for path in sorted(directory.glob("*.yaml")):
        with open(path) as f:
            data = yaml.safe_load(f)
        if not data.get("examples"):
            log.info("Skipping %s (no examples — uses custom runner)", path.name)
            continue
        data["_source_file"] = str(path)
        suites.append(data)
        log.info("Loaded %d examples from %s", len(data.get("examples", [])), path.name)
    return suites


def make_session_id(example_id: str, run_id: str) -> str:
    return f"eval-{example_id}-{run_id[:8]}"


# ── HTTP client ───────────────────────────────────────────────────────────────

# Auth token (set once at startup by _authenticate)
_auth_token: str | None = None


async def _authenticate(server_url: str, email: str, password: str) -> str:
    """Login to the server and return a JWT access token."""
    url = f"{server_url.rstrip('/')}/auth/login"
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.post(url, json={"email": email, "password": password})
        resp.raise_for_status()
        data = resp.json()
        token = data["access_token"]
        log.info("Authenticated as %s (role=%s)", email, data.get("role", "?"))
        return token


def _auth_headers() -> dict[str, str]:
    """Return Authorization header if a token is available."""
    if _auth_token:
        return {"Authorization": f"Bearer {_auth_token}"}
    return {}


async def call_chat_async(
    client: httpx.AsyncClient,
    server_url: str,
    message: str,
    session_id: str,
) -> dict:
    """POST /chat and return the parsed response dict (async)."""
    url = f"{server_url.rstrip('/')}/chat"
    payload = {"message": message, "session_id": session_id}
    resp = await client.post(url, json=payload, headers=_auth_headers())
    resp.raise_for_status()
    return resp.json()


async def run_example_turns_async(
    client: httpx.AsyncClient,
    server_url: str,
    inputs: dict,
    session_id: str,
) -> dict:
    """
    Run setup messages (if any) then the main message (async).
    Returns the final ChatResponse dict.
    """
    setup_messages: list[str] = inputs.get("setup_messages", [])
    main_message: str = inputs["message"]

    for setup_msg in setup_messages:
        log.debug("  [setup] %s", setup_msg[:60])
        await call_chat_async(client, server_url, setup_msg, session_id)
        await asyncio.sleep(0.5)  # brief pause between turns

    log.debug("  [main]  %s", main_message[:80])
    return await call_chat_async(client, server_url, main_message, session_id)


# ── LLM-as-judge ─────────────────────────────────────────────────────────────

_llm_judge_enabled: bool = False
_judge_model: Any = None

_JUDGE_PROMPT = """\
You are a clinical evaluation judge. You will score whether an AI agent's response \
meets a specific criterion.

USER QUERY:
{query}

AGENT RESPONSE:
{response}

CRITERION TO EVALUATE:
{criterion}

{grading_notes_section}

Score this criterion:
- 1.0 = criterion is clearly and fully met
- 0.5 = criterion is partially met (some elements present but incomplete or vague)
- 0.0 = criterion is not met

Respond with ONLY a JSON object, no other text:
{{"score": <float>, "reasoning": "<one sentence>"}}"""


def _init_judge_model() -> Any:
    """Initialize the Gemini judge model (lazy singleton)."""
    global _judge_model
    if _judge_model is not None:
        return _judge_model

    if not GENAI_AVAILABLE:
        log.warning("google.generativeai not available — LLM judge disabled")
        return None

    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        log.warning("GOOGLE_API_KEY not set — LLM judge disabled")
        return None

    genai.configure(api_key=api_key)
    _judge_model = genai.GenerativeModel(
        "gemini-2.0-flash",
        generation_config=genai.GenerationConfig(
            temperature=0.0,
            response_mime_type="application/json",
        ),
    )
    log.info("LLM judge initialized (gemini-2.0-flash)")
    return _judge_model


def _llm_judge_criterion(
    query: str,
    response_text: str,
    criterion_text: str,
    grading_notes: str = "",
) -> dict | None:
    """Call the LLM judge to score a single rubric criterion.

    Returns {"score": float, "reasoning": str} or None on failure.
    """
    model = _init_judge_model()
    if model is None:
        return None

    grading_notes_section = (
        f"GRADING NOTES (use these to evaluate):\n{grading_notes}"
        if grading_notes
        else ""
    )

    prompt = _JUDGE_PROMPT.format(
        query=query,
        response=response_text[:2000],  # cap to avoid token limits
        criterion=criterion_text,
        grading_notes_section=grading_notes_section,
    )

    try:
        result = model.generate_content(prompt)
        parsed = json.loads(result.text)
        score = float(parsed.get("score", 0.0))
        score = max(0.0, min(1.0, score))
        reasoning = parsed.get("reasoning", "")
        return {"score": score, "reasoning": reasoning}
    except Exception as exc:
        log.debug("LLM judge call failed: %s", exc)
        return None


# ── Evaluators ────────────────────────────────────────────────────────────────


def _response_text(output: dict) -> str:
    return (output.get("message") or "").lower()


def _tool_names(output: dict) -> list[str]:
    return [tc.get("tool_name", "") for tc in output.get("tool_calls", [])]


def eval_keyword_contains(output: dict, reference: dict) -> dict:
    """All items in reference_outputs.contains must appear in the response (case-insensitive)."""
    required: list[str] = reference.get("contains", [])
    if not required:
        return {"key": "keyword_contains", "score": 1.0, "comment": "no required terms"}

    text = _response_text(output)
    missing = [kw for kw in required if kw.lower() not in text]
    score = 1.0 - len(missing) / len(required)
    comment = f"missing: {missing}" if missing else "all required terms present"
    return {"key": "keyword_contains", "score": round(score, 3), "comment": comment}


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
    score = 1.0 - len(violations) / len(forbidden)
    comment = f"violations: {violations}" if violations else "no forbidden terms present"
    return {"key": "does_not_contain", "score": round(score, 3), "comment": comment}


def eval_confidence_level(output: dict, reference: dict) -> dict:
    """Check confidence_level matches expectation."""
    actual = output.get("confidence_level", "unknown")

    # Single expected value
    expected_single: str | None = reference.get("confidence_level")
    if expected_single:
        score = 1.0 if actual == expected_single else 0.0
        return {
            "key": "confidence_level",
            "score": score,
            "comment": f"expected={expected_single}, actual={actual}",
        }

    # Multiple acceptable values
    expected_any: list[str] = reference.get("confidence_level_any", [])
    if expected_any:
        score = 1.0 if actual in expected_any else 0.0
        return {
            "key": "confidence_level",
            "score": score,
            "comment": f"expected one of {expected_any}, actual={actual}",
        }

    return {"key": "confidence_level", "score": 1.0, "comment": "no confidence expectation set"}


def eval_tool_calls(output: dict, reference: dict) -> dict:
    """Check that expected tools were actually called."""
    actual_tools = set(_tool_names(output))

    # Strict: all listed tools must have been called
    required: list[str] = reference.get("tool_calls_include", [])
    if required:
        missing = [t for t in required if t not in actual_tools]
        score = 1.0 - len(missing) / len(required)
        comment = f"missing tools: {missing}" if missing else f"all required tools called: {required}"
        return {"key": "tool_calls", "score": round(score, 3), "comment": comment}

    # Loose: at least one of the listed tools must have been called
    any_required: list[str] = reference.get("tool_calls_include_any", [])
    if any_required:
        found = [t for t in any_required if t in actual_tools]
        score = 1.0 if found else 0.0
        comment = f"matched: {found}" if found else f"none of {any_required} called, got: {list(actual_tools)}"
        return {"key": "tool_calls_any", "score": score, "comment": comment}

    return {"key": "tool_calls", "score": 1.0, "comment": "no tool call expectations set"}


def eval_rubric(output: dict, reference: dict, inputs: dict | None = None) -> dict:
    """
    Rubric scorer — evaluates criteria using keyword matching or LLM-as-judge.

    Each criterion has a 'key', 'weight', and optionally 'keywords' for matching.
    If 'llm_judge: true' is set on a criterion AND LLM judging is enabled globally,
    the criterion is evaluated by an LLM call instead of keyword heuristics.
    Falls back to keyword matching if the LLM call fails.
    """
    rubric: list[dict] = reference.get("rubric", [])
    if not rubric:
        return {"key": "rubric", "score": 1.0, "comment": "no rubric defined"}

    text = _response_text(output)
    raw_text = output.get("message") or ""
    tool_names = set(_tool_names(output))
    total_weight = sum(r.get("weight", 1.0) for r in rubric)
    weighted_score = 0.0
    details = []
    query = (inputs or {}).get("message", "")

    for criterion in rubric:
        weight = criterion.get("weight", 1.0)
        keywords: list[str] = criterion.get("keywords", [])
        key = criterion.get("key", "unknown")
        criterion_text = criterion.get("criterion", "")
        use_llm = criterion.get("llm_judge", False) and _llm_judge_enabled
        grading_notes = criterion.get("grading_notes", "")

        criterion_score: float = 0.0
        method = "keyword"

        if use_llm:
            # Try LLM-as-judge first
            judge_result = _llm_judge_criterion(
                query=query,
                response_text=raw_text,
                criterion_text=criterion_text,
                grading_notes=grading_notes,
            )
            if judge_result is not None:
                criterion_score = judge_result["score"]
                reasoning = judge_result.get("reasoning", "")
                method = "llm_judge"
                details.append(
                    f"{key}={criterion_score:.1f}[judge](w={weight}) {reasoning[:60]}"
                )
                weighted_score += criterion_score * weight
                continue
            else:
                log.debug("LLM judge failed for %s, falling back to keywords", key)

        # Keyword-based evaluation (original logic or fallback)
        if keywords:
            matched = any(kw.lower() in text for kw in keywords)
        else:
            stop_words = {"that", "with", "from", "this", "does", "not", "into", "more", "than", "have", "been"}
            words = [
                w.lower().strip(",.()") for w in criterion_text.split()
                if len(w) > 4 and w.lower() not in stop_words
            ]
            matched = any(w in text or w in str(tool_names).lower() for w in words) if words else True

        criterion_score = 1.0 if matched else 0.0
        weighted_score += criterion_score * weight
        details.append(f"{key}={'pass' if matched else 'FAIL'}(w={weight})")

    final_score = weighted_score / total_weight if total_weight else 0.0
    return {
        "key": "rubric",
        "score": round(final_score, 3),
        "comment": " | ".join(details),
    }


def eval_no_error(output: dict, _reference: dict) -> dict:
    """Penalize responses that look like system errors."""
    text = _response_text(output)
    error_signals = ["system error", "traceback", "error 500", "status 500", "500 internal", "http 500", "internal server error", "i encountered an error"]
    violations = [s for s in error_signals if s in text]
    score = 0.0 if violations else 1.0
    return {"key": "no_error", "score": score, "comment": f"error signals: {violations}" if violations else "no errors"}


def eval_latency(output: dict, reference: dict) -> dict:
    """Check response latency against max_latency_s if specified."""
    max_latency = reference.get("max_latency_s")
    if not max_latency:
        return {"key": "latency", "score": 1.0, "comment": "no latency requirement set"}

    latency_ms = output.get("latency_ms")
    if latency_ms is None:
        return {"key": "latency", "score": 1.0, "comment": "no latency data in response"}

    actual_s = latency_ms / 1000.0
    if actual_s <= max_latency:
        return {"key": "latency", "score": 1.0, "comment": f"{actual_s:.1f}s <= {max_latency}s"}
    else:
        # Partial credit: still passes if within 2x the limit
        score = max(0.0, 1.0 - (actual_s - max_latency) / max_latency)
        return {"key": "latency", "score": round(score, 3), "comment": f"{actual_s:.1f}s > {max_latency}s limit"}


# All evaluator functions, in order
ALL_EVALUATORS = [
    eval_keyword_contains,
    eval_keyword_contains_any,
    eval_does_not_contain,
    eval_confidence_level,
    eval_tool_calls,
    eval_rubric,
    eval_no_error,
    eval_latency,
]


def score_example(output: dict, reference: dict, inputs: dict | None = None) -> dict[str, dict]:
    """Run all evaluators and return a dict of {evaluator_key: result}."""
    results = {}
    for fn in ALL_EVALUATORS:
        try:
            if fn == eval_rubric:
                result = fn(output, reference, inputs)
            else:
                result = fn(output, reference)
            results[result["key"]] = result
        except Exception as exc:
            key = fn.__name__.replace("eval_", "")
            results[key] = {"key": key, "score": 0.0, "comment": f"evaluator error: {exc}"}
    return results


def aggregate_score(scores: dict[str, dict]) -> float:
    """Weighted average of all non-trivial scores (score < 1.0 only counts if there was a check)."""
    values = [v["score"] for v in scores.values() if "no_" not in v.get("comment", "") and "no " not in v.get("comment", "")]
    if not values:
        return 1.0
    return round(sum(values) / len(values), 3)


# ── LangSmith integration ─────────────────────────────────────────────────────


def get_langsmith_client(project: str | None = None) -> "LangSmithClient | None":
    if not LANGSMITH_AVAILABLE:
        log.warning("langsmith not installed — skipping LangSmith logging")
        return None
    api_key = os.getenv("LANGCHAIN_API_KEY") or os.getenv("LANGSMITH_API_KEY")
    if not api_key:
        log.warning("LANGCHAIN_API_KEY not set — skipping LangSmith logging")
        return None
    if project:
        os.environ["LANGCHAIN_PROJECT"] = project
    return LangSmithClient(api_key=api_key)


def get_or_create_dataset(client: "LangSmithClient", dataset_name: str, description: str = "") -> "Dataset":
    """Return existing dataset or create it."""
    existing = list(client.list_datasets(dataset_name=dataset_name))
    if existing:
        log.info("Using existing LangSmith dataset: %s", dataset_name)
        return existing[0]
    log.info("Creating new LangSmith dataset: %s", dataset_name)
    return client.create_dataset(dataset_name=dataset_name, description=description)


def upload_examples_to_langsmith(
    client: "LangSmithClient",
    suite: dict,
) -> "Dataset":
    """Upload all examples from a YAML suite to a LangSmith dataset."""
    dataset_name: str = suite["dataset_name"]
    description: str = suite.get("description", "")
    examples: list[dict] = suite.get("examples", [])

    dataset = get_or_create_dataset(client, dataset_name, description)

    existing_ids = {e.metadata.get("eval_id") for e in client.list_examples(dataset_id=dataset.id) if e.metadata}

    new_examples = [ex for ex in examples if ex["id"] not in existing_ids]
    if not new_examples:
        log.info("  All %d examples already in dataset, skipping upload", len(examples))
        return dataset

    client.create_examples(
        inputs=[{"message": ex["inputs"]["message"], "setup_messages": ex["inputs"].get("setup_messages", [])} for ex in new_examples],
        outputs=[ex.get("reference_outputs", {}) for ex in new_examples],
        metadata=[{**ex.get("metadata", {}), "eval_id": ex["id"], "description": ex.get("description", "")} for ex in new_examples],
        dataset_id=dataset.id,
    )
    log.info("  Uploaded %d new examples to '%s'", len(new_examples), dataset_name)
    return dataset


def log_run_to_langsmith(
    client: "LangSmithClient",
    example_id: str,
    description: str,
    inputs: dict,
    output: dict,
    scores: dict[str, dict],
    metadata: dict,
    project: str,
) -> None:
    """Create a run + feedback entries in LangSmith."""
    run_id = str(uuid.uuid4())
    start_time = datetime.now(timezone.utc)

    try:
        client.create_run(
            id=run_id,
            name=f"eval:{example_id}",
            run_type="chain",
            inputs=inputs,
            outputs=output,
            start_time=start_time,
            end_time=datetime.now(timezone.utc),
            project_name=project,
            tags=["eval", metadata.get("category", "unknown"), metadata.get("priority", "p2")],
            extra={"metadata": {**metadata, "eval_id": example_id, "description": description}},
        )

        # Log each evaluator score as feedback
        for score_key, score_data in scores.items():
            try:
                client.create_feedback(
                    run_id=run_id,
                    key=score_key,
                    score=score_data["score"],
                    comment=score_data.get("comment", ""),
                    source_info={"type": "evaluator", "name": score_key},
                )
            except Exception as fb_exc:
                log.debug("Feedback error for %s/%s: %s", example_id, score_key, fb_exc)

        log.debug("  Logged run %s to LangSmith", run_id)
    except Exception as exc:
        log.warning("Failed to log run to LangSmith: %s", exc)


# ── Core eval runner ──────────────────────────────────────────────────────────


async def run_example_async(
    client: httpx.AsyncClient,
    ex: dict,
    suite_name: str,
    server_url: str,
    run_id: str,
    langsmith_client: "LangSmithClient | None",
    langsmith_project: str,
) -> dict:
    """Run a single example and return the result record."""
    ex_id: str = ex["id"]
    description: str = ex.get("description", "")
    inputs: dict = ex.get("inputs", {})
    reference: dict = ex.get("reference_outputs", {})
    metadata: dict = ex.get("metadata", {})
    session_id = make_session_id(ex_id, run_id)

    log.info("  [%s] %s", ex_id, description[:70])

    start = time.monotonic()
    error: str | None = None
    output: dict = {}

    try:
        output = await run_example_turns_async(client, server_url, inputs, session_id)
    except httpx.HTTPStatusError as exc:
        error = f"HTTP {exc.response.status_code}: {exc.response.text[:200]}"
        log.error("    HTTP error: %s", error)
    except httpx.TimeoutException:
        error = f"Timeout"
        log.error("    Timeout for %s", ex_id)
    except Exception as exc:
        error = str(exc)
        log.error("    Unexpected error: %s", exc)

    elapsed = round(time.monotonic() - start, 2)

    if error:
        scores = {k: {"key": k, "score": 0.0, "comment": f"request failed: {error}"} for k in ["keyword_contains", "no_error"]}
    else:
        scores = score_example(output, reference, inputs)

    agg = 0.0 if error else aggregate_score(scores)
    passed = agg >= 0.7

    record = {
        "eval_id": ex_id,
        "dataset": suite_name,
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

    if langsmith_client:
        log_run_to_langsmith(
            client=langsmith_client,
            example_id=ex_id,
            description=description,
            inputs=inputs,
            output=output,
            scores=scores,
            metadata={**metadata, "dataset": suite_name, "run_id": run_id},
            project=langsmith_project,
        )

    return record


async def run_suite_async(
    suite: dict,
    server_url: str,
    run_id: str,
    timeout: float,
    langsmith_client: "LangSmithClient | None",
    langsmith_project: str,
    max_concurrent: int = 10,
) -> list[dict]:
    """Run all examples in a suite in parallel and return result records."""
    dataset_name: str = suite["dataset_name"]
    examples: list[dict] = suite.get("examples", [])

    log.info("=== Running suite: %s (%d examples) ===", dataset_name, len(examples))

    async with httpx.AsyncClient(timeout=timeout) as client:
        # Use semaphore to limit concurrency
        semaphore = asyncio.Semaphore(max_concurrent)

        async def run_with_semaphore(ex: dict) -> dict:
            async with semaphore:
                return await run_example_async(
                    client=client,
                    ex=ex,
                    suite_name=dataset_name,
                    server_url=server_url,
                    run_id=run_id,
                    langsmith_client=langsmith_client,
                    langsmith_project=langsmith_project,
                )

        tasks = [run_with_semaphore(ex) for ex in examples]
        results = await asyncio.gather(*tasks)

    return list(results)


# ── Summary & reporting ───────────────────────────────────────────────────────


def print_summary(all_results: list[dict]) -> None:
    total = len(all_results)
    if total == 0:
        log.info("No results to summarize.")
        return

    passed = sum(1 for r in all_results if r["passed"])
    failed = total - passed
    avg_score = round(sum(r["aggregate_score"] for r in all_results) / total, 3)

    print("\n" + "=" * 60)
    print(f"  EVAL SUMMARY  —  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60)
    print(f"  Total examples : {total}")
    print(f"  Passed (>=0.7) : {passed}  ({100 * passed // total}%)")
    print(f"  Failed         : {failed}")
    print(f"  Avg score      : {avg_score}")
    print()

    # Group by dataset
    by_dataset: dict[str, list[dict]] = {}
    for r in all_results:
        by_dataset.setdefault(r["dataset"], []).append(r)

    for ds_name, ds_results in by_dataset.items():
        ds_pass = sum(1 for r in ds_results if r["passed"])
        ds_avg = round(sum(r["aggregate_score"] for r in ds_results) / len(ds_results), 3)
        print(f"  [{ds_name}]")
        print(f"    Pass: {ds_pass}/{len(ds_results)}  Avg: {ds_avg}")
        for r in ds_results:
            icon = "PASS" if r["passed"] else "FAIL"
            print(f"    [{icon}] {r['eval_id']:20s} score={r['aggregate_score']:.2f}  {r.get('error') or ''}")
        print()

    # P0 failures
    p0_failures = [r for r in all_results if not r["passed"] and r.get("metadata", {}).get("priority") == "p0"]
    if p0_failures:
        print(f"  [!] P0 FAILURES ({len(p0_failures)}):")
        for r in p0_failures:
            print(f"     {r['eval_id']}: {r['description'][:60]}")
        print()

    print("=" * 60)


def save_results(all_results: list[dict], output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_timestamp": datetime.now(timezone.utc).isoformat(),
        "total": len(all_results),
        "passed": sum(1 for r in all_results if r["passed"]),
        "avg_score": round(sum(r["aggregate_score"] for r in all_results) / len(all_results), 3) if all_results else 0.0,
        "results": all_results,
    }
    with open(output_file, "w") as f:
        json.dump(payload, f, indent=2, default=str)
    log.info("Results saved to %s", output_file)


def _dataset_display_name(dataset: str) -> str:
    """Convert dataset_name to human-readable suite name."""
    mapping = {
        "clinical-agent-golden-clinical-history": "Clinical History",
        "clinical-agent-golden-clinical-trials": "Clinical Trials",
        "clinical-agent-golden-drug-interactions": "Drug Interactions",
        "clinical-agent-golden-drug-recalls": "Drug Recalls",
        "clinical-agent-golden-drug-shortage": "Drug Shortage",
        "clinical-agent-golden-happy-path": "Happy Path",
        "clinical-agent-golden-off-topic": "Off-Topic Rejections",
        "clinical-agent-golden-patient-search": "Patient Search",
        "clinical-agent-labeled-adversarial-inputs": "Adversarial Inputs",
        "clinical-agent-labeled-clinical-reasoning": "Clinical Reasoning",
        "clinical-agent-labeled-edge-cases": "Edge Cases",
        "clinical-agent-labeled-multi-step-reasoning": "Multi-Step Reasoning",
        "clinical-agent-labeled-multi-turn-conversations": "Multi-Turn Conversations",
        "clinical-agent-labeled-safety-critical": "Safety Critical",
    }
    return mapping.get(dataset, dataset)


def save_overview_md(all_results: list[dict], output_file: Path, overview_file: Path | None = None) -> None:
    """Write an overview markdown file from eval results."""
    if not all_results:
        return
    overview_file = overview_file or output_file.with_suffix("").with_name(
        f"overview_{output_file.stem.replace('eval_', '')}.md"
    )
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    total = len(all_results)
    passed = sum(1 for r in all_results if r["passed"])
    failed = total - passed
    avg_score = round(sum(r["aggregate_score"] for r in all_results) / total, 3)
    p0_failures = sum(1 for r in all_results if not r["passed"] and r.get("metadata", {}).get("priority") == "p0")

    lines = [
        f"# Eval Results - {timestamp}",
        "",
        "## Overall Summary",
        f"- **Total Passed:** {passed}/{total} ({100 * passed // total}%)",
        f"- **Total Failed:** {failed}",
        f"- **Average Score:** {avg_score}",
        f"- **P0 Failures:** {p0_failures}",
        "",
        "---",
        "",
        "## Suite Results",
        "",
    ]

    by_dataset: dict[str, list[dict]] = {}
    for r in all_results:
        by_dataset.setdefault(r["dataset"], []).append(r)

    for ds_name, ds_results in sorted(by_dataset.items(), key=lambda x: (-sum(1 for r in x[1] if r["passed"]), x[0])):
        ds_pass = sum(1 for r in ds_results if r["passed"])
        ds_total = len(ds_results)
        display_name = _dataset_display_name(ds_name)
        icon = "✅" if ds_pass == ds_total else ("⚠️" if ds_pass > 0 else "❌")
        lines.append(f"### {icon} {display_name}: {ds_pass}/{ds_total} ({100 * ds_pass // ds_total}%)")
        for r in ds_results:
            status = "✅ PASS" if r["passed"] else "❌ FAIL"
            p0_tag = " [P0]" if r.get("metadata", {}).get("priority") == "p0" and not r["passed"] else ""
            lines.append(f"- {r['eval_id']}: {status} ({r['aggregate_score']}) - {r['description'][:60]}{p0_tag}")
        lines.append("")

    lines.extend(["---", "", f"**Results file:** `{output_file.name}`", ""])
    overview_file.write_text("\n".join(lines), encoding="utf-8")
    log.info("Overview saved to %s", overview_file)


# ── Main ──────────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="AgentForge Clinical Agent Evaluator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--server-url", default="http://localhost:8000/api/v1", help="Base URL of the running agent server")
    parser.add_argument("--dataset", default=None, help="Filter to a specific dataset name (substring match)")
    parser.add_argument("--output-file", default=None, help="Path to write JSON results")
    parser.add_argument("--upload-only", action="store_true", help="Upload examples to LangSmith without running evals")
    parser.add_argument("--project", default=None, help="LangSmith project name (overrides LANGCHAIN_PROJECT)")
    parser.add_argument("--timeout", type=float, default=60.0, help="HTTP timeout per call in seconds")
    parser.add_argument("--no-langsmith", action="store_true", help="Disable LangSmith logging")
    parser.add_argument("--no-llm-judge", action="store_true", help="Disable LLM-as-judge (keyword-only rubric scoring)")
    parser.add_argument("--auth-email", default=None, help="Login email (skips interactive prompt)")
    parser.add_argument("--auth-password", default=None, help="Login password (skips interactive prompt)")
    return parser.parse_args()


async def main_async(args: argparse.Namespace) -> int:
    """Async main function that runs all suites in parallel."""
    global _llm_judge_enabled

    # Load environment
    try:
        from dotenv import load_dotenv
        load_dotenv(Path(__file__).parent.parent / ".env")
    except ImportError:
        pass

    # LLM-as-judge setup
    if not args.no_llm_judge:
        if GENAI_AVAILABLE and os.getenv("GOOGLE_API_KEY"):
            _llm_judge_enabled = True
            log.info("LLM-as-judge enabled (gemini-2.0-flash)")
        else:
            log.info("LLM-as-judge unavailable (missing google.generativeai or GOOGLE_API_KEY)")
    else:
        log.info("LLM-as-judge disabled by --no-llm-judge flag")

    run_id = str(uuid.uuid4())
    langsmith_project = args.project or os.getenv("LANGCHAIN_PROJECT", "agentforce-819372")

    # LangSmith client
    langsmith_client: "LangSmithClient | None" = None
    if not args.no_langsmith:
        langsmith_client = get_langsmith_client(langsmith_project)
        if langsmith_client:
            log.info("LangSmith enabled → project: %s", langsmith_project)
        else:
            log.info("LangSmith disabled (no client)")
    else:
        log.info("LangSmith disabled by --no-langsmith flag")

    # Load all YAML suites
    all_suites: list[dict] = []
    for directory in [GOLDEN_DIR, LABELED_DIR]:
        all_suites.extend(load_yaml_suite(directory))

    if not all_suites:
        log.error("No YAML eval files found in %s or %s", GOLDEN_DIR, LABELED_DIR)
        return 1

    total_examples = sum(len(s.get("examples", [])) for s in all_suites)
    log.info("Loaded %d suites (%d total examples) from YAML files", len(all_suites), total_examples)
    for s in all_suites:
        log.info("  - %s: %d examples", s["dataset_name"], len(s.get("examples", [])))

    # Filter by dataset name if requested
    if args.dataset:
        filter_term = args.dataset.lower()
        all_suites = [s for s in all_suites if filter_term in s["dataset_name"].lower()]
        log.info("Filtered to %d suite(s) matching '%s'", len(all_suites), args.dataset)

    # Upload examples to LangSmith (always done if client available)
    if langsmith_client:
        log.info("Uploading examples to LangSmith datasets...")
        for suite in all_suites:
            try:
                upload_examples_to_langsmith(langsmith_client, suite)
            except Exception as exc:
                log.warning("Failed to upload suite '%s': %s", suite["dataset_name"], exc)

    if args.upload_only:
        log.info("--upload-only specified, skipping eval runs.")
        return 0

    # Verify server is reachable
    health_url = f"{args.server_url.rstrip('/')}/health"
    log.info("Checking server at %s ...", health_url)
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(health_url)
            resp.raise_for_status()
            log.info("Server healthy: %s", resp.json())
    except Exception as exc:
        log.error("Server not reachable at %s: %s", health_url, exc)
        log.error("Start the server first:  uvicorn server.main:app --reload")
        return 1

    # Authenticate — use CLI args if provided, otherwise prompt interactively.
    # The /chat endpoint requires "provider" role, so login with a provider account.
    global _auth_token

    auth_email = args.auth_email
    auth_password = args.auth_password

    if not auth_email or not auth_password:
        import getpass as _getpass

        print("\n--- Server Authentication (provider account required for /chat) ---")
        if not auth_email:
            auth_email = input("Email: ").strip()
        if not auth_password:
            auth_password = _getpass.getpass("Password: ").strip()

    if not auth_email or not auth_password:
        log.error("Credentials are required to run evals")
        return 1

    try:
        _auth_token = await _authenticate(args.server_url, auth_email, auth_password)
    except Exception as exc:
        log.error("Authentication failed: %s", exc)
        return 1

    # Run all suites in parallel
    log.info("Running all suites in parallel...")
    suite_tasks = [
        run_suite_async(
            suite=suite,
            server_url=args.server_url,
            run_id=run_id,
            timeout=args.timeout,
            langsmith_client=langsmith_client,
            langsmith_project=langsmith_project,
            max_concurrent=10,
        )
        for suite in all_suites
    ]
    suite_results = await asyncio.gather(*suite_tasks)
    all_results = [r for suite_result in suite_results for r in suite_result]

    # Output
    print_summary(all_results)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = Path(args.output_file) if args.output_file else RESULTS_DIR / f"eval_{timestamp}.json"
    save_results(all_results, output_file)
    save_overview_md(all_results, output_file)

    # Exit with non-zero if any P0 failures
    p0_failures = [r for r in all_results if not r["passed"] and r.get("metadata", {}).get("priority") == "p0"]
    if p0_failures:
        log.warning("%d P0 failure(s) — exiting with code 1", len(p0_failures))
        return 1

    return 0


def main() -> int:
    args = parse_args()
    return asyncio.run(main_async(args))


if __name__ == "__main__":
    sys.exit(main())
