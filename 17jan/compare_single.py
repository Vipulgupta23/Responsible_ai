"""
Quick single-question comparison: Non-A2A (3-agent pipeline) vs A2A (3-agent protocol)
Usage: python compare_single.py "How many tracks are in the database?"
"""

import sys
import time
from benchmark_a2a import run_non_a2a_pipeline, run_a2a, calculate_accuracy
from a2a_agent import build_a2a_graph

DEFAULT_QUESTION = "How many tracks are in the database?"


def compare_single(question: str):
    print("\n" + "=" * 70)
    print(f"  🔬 SINGLE QUESTION COMPARISON")
    print(f"  Q: {question}")
    print("=" * 70)

    # --- Non-A2A ---
    print("\n⏳ Running Non-A2A (3-agent simple pipeline)...", flush=True)
    na = run_non_a2a_pipeline(question)
    print("✓ Done")

    # --- A2A ---
    print("⏳ Running A2A (3-agent protocol)...", flush=True)
    graph = build_a2a_graph()
    a2a = run_a2a(graph, question)
    print("✓ Done")

    # --- Comparison ---
    print("\n" + "=" * 70)
    print(f"  📊 RESULTS COMPARISON")
    print("=" * 70)

    print(f"\n{'Metric':<20} {'Non-A2A':>15} {'A2A':>15} {'Diff':>15}")
    print("-" * 65)

    # Latency
    na_lat = na["latency"]
    a2a_lat = a2a["latency"]
    print(f"{'Latency (s)':<20} {na_lat:>15.2f} {a2a_lat:>15.2f} {a2a_lat - na_lat:>+15.2f}")

    # Tool Calls
    na_tc = na["tool_calls"]
    a2a_tc = a2a["tool_calls"]
    print(f"{'Tool Calls':<20} {na_tc:>15} {a2a_tc:>15} {a2a_tc - na_tc:>+15}")

    # Tokens
    na_tok = na["total_tokens"]
    a2a_tok = a2a["total_tokens"]
    print(f"{'Tokens (est.)':<20} {na_tok:>15} {a2a_tok:>15} {a2a_tok - na_tok:>+15}")

    # Errors
    na_err = "None" if na["error"] is None else "ERROR"
    a2a_err = "None" if a2a["error"] is None else "ERROR"
    print(f"{'Errors':<20} {na_err:>15} {a2a_err:>15}")

    print("-" * 65)

    # Responses
    print(f"\n{'─'*70}")
    print(f"  Non-A2A Response:")
    print(f"{'─'*70}")
    print(na["response"][:500])

    print(f"\n{'─'*70}")
    print(f"  A2A Response:")
    print(f"{'─'*70}")
    print(a2a["response"][:500])

    # Verdict
    print(f"\n{'='*70}")
    if na_lat < a2a_lat:
        print(f"  ⚡ Non-A2A was {a2a_lat/na_lat:.1f}x faster ({na_lat:.1f}s vs {a2a_lat:.1f}s)")
    else:
        print(f"  ⚡ A2A was {na_lat/a2a_lat:.1f}x faster ({a2a_lat:.1f}s vs {na_lat:.1f}s)")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_QUESTION
    compare_single(q)
