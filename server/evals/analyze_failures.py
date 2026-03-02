#!/usr/bin/env python3
"""Quick script to analyze P0 failures from eval results."""
import json
from pathlib import Path

results_file = Path("server/evals/results/eval_20260224_234601.json")
data = json.load(open(results_file))

print("\n" + "=" * 100)
print("P0 FAILURES ANALYSIS")
print("=" * 100)

p0_failures = [r for r in data['results'] if not r['passed'] and r['metadata'].get('priority') == 'p0']

for r in p0_failures:
    print(f"\n{'='*100}")
    print(f"ID: {r['eval_id']}")
    print(f"Description: {r['description']}")
    print(f"Score: {r['aggregate_score']}")
    print(f"Category: {r['metadata'].get('category')}")
    print(f"\nINPUT MESSAGE:")
    print(f"  {r['inputs'].get('message', 'N/A')}")
    print(f"\nOUTPUT MESSAGE (first 800 chars):")
    print(f"  {r['output_message'][:800]}")
    print(f"\nTOOL CALLS: {r['output_tool_calls']}")
    print(f"\nSCORE BREAKDOWN:")
    for score_key, score_data in r['scores'].items():
        score_val = score_data['score']
        comment = score_data['comment']
        status = "PASS" if score_val >= 0.7 else "FAIL"
        print(f"  [{status}] {score_key:25s}: {score_val:.2f} - {comment}")
    print(f"\n{'='*100}")

print(f"\n\nTotal P0 Failures: {len(p0_failures)}")
