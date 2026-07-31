"""
Benchmark: A2A Multi-Agent vs Non-A2A ReactAgent

Runs the same 20 test questions through both systems and compares:
  - Latency (end-to-end response time)
  - Accuracy (keyword matching against ground truth)
  - Total token usage (character-based estimation)
  - Tool calls

Outputs:
  1. CSV:      a2a_benchmark_results.csv
  2. JSON:     a2a_benchmark_traces.json
  3. Markdown: a2a_comparison_report.md
  4. Printed summary to console
"""

import json
import time
import csv
import statistics
from datetime import datetime
from typing import List, Dict

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage

from langchain_ollama import ChatOllama

# Import A2A agent and shared resources
from a2a_agent import (
    build_a2a_graph, run_a2a_query, A2ATracedAgent, OLLAMA_MODEL,
    list_tables, get_schema, execute_sql,
    SQL_TOOLS, SQL_TOOL_MAP, SQL_AGENT_MAX_ITERATIONS,
    PLANNER_SYSTEM_PROMPT, SQL_AGENT_SYSTEM_PROMPT, RESPONSE_AGENT_SYSTEM_PROMPT,
)


# ============================================================================
# NON-A2A: 3-Agent Simple Pipeline (NO A2A Protocol)
# ============================================================================
# Uses the SAME 3 agents (Planner, SQL, Response) but WITHOUT:
#   - Agent Cards
#   - Structured message passing
#   - Agent authentication
#   - Agent discovery
# Instead, agents are called as simple functions with direct data passing.
# ============================================================================

def non_a2a_planner(query: str, llm) -> str:
    """Non-A2A Planner: Simple function call, no agent card or structured message."""
    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=f"Create a plan to answer this user question:\n\n{query}")
    ]
    response = llm.invoke(messages)
    return response.content if response.content else "Unable to create plan."


def non_a2a_sql_agent(query: str, plan: str, llm_with_tools) -> tuple:
    """Non-A2A SQL Agent: Simple function call with tool loop, no structured messages."""
    inner_messages = [
        SystemMessage(content=SQL_AGENT_SYSTEM_PROMPT),
        HumanMessage(content=(
            f"Execute this plan to answer the user's question.\n\n"
            f"USER QUESTION: {query}\n\n"
            f"PLAN:\n{plan}\n\n"
            f"Start by listing tables, then get relevant schemas, then execute SQL."
        ))
    ]

    tool_calls_count = 0
    sql_results = ""

    for iteration in range(SQL_AGENT_MAX_ITERATIONS):
        response = llm_with_tools.invoke(inner_messages)
        inner_messages.append(response)

        if hasattr(response, "tool_calls") and response.tool_calls:
            for tool_call in response.tool_calls:
                tool_name = tool_call["name"]
                tool_args = tool_call["args"]
                tool_fn = SQL_TOOL_MAP.get(tool_name)
                if tool_fn:
                    result = tool_fn.invoke(tool_args)
                else:
                    result = f"Unknown tool: {tool_name}"
                tool_calls_count += 1
                inner_messages.append(
                    ToolMessage(content=result, tool_call_id=tool_call["id"])
                )
        else:
            sql_results = response.content if response.content else "No results obtained."
            break
    else:
        sql_results = response.content if response.content else "Max iterations reached."

    return sql_results, tool_calls_count


def non_a2a_response_agent(query: str, plan: str, sql_results: str, llm) -> str:
    """Non-A2A Response Agent: Simple function call, no agent card."""
    messages = [
        SystemMessage(content=RESPONSE_AGENT_SYSTEM_PROMPT),
        HumanMessage(content=(
            f"Format the following SQL results into a friendly answer.\n\n"
            f"USER QUESTION: {query}\n\n"
            f"PLAN EXECUTED:\n{plan}\n\n"
            f"RAW SQL RESULTS:\n{sql_results}"
        ))
    ]
    response = llm.invoke(messages)
    return response.content if response.content else "I couldn't generate a response."


def run_non_a2a_pipeline(query: str) -> dict:
    """Run query through 3-agent simple pipeline (NO A2A protocol).

    Same 3 agents as A2A, but just direct function calls — no agent cards,
    no structured messages, no authentication.
    """
    # Create 3 separate LLM instances (same as A2A)
    planner_llm = ChatOllama(model=OLLAMA_MODEL, temperature=0.3)
    sql_llm = ChatOllama(model=OLLAMA_MODEL, temperature=0.1).bind_tools(SQL_TOOLS)
    response_llm = ChatOllama(model=OLLAMA_MODEL, temperature=0.5)

    start_time = time.time()
    try:
        # Step 1: Planner (direct call)
        plan = non_a2a_planner(query, planner_llm)

        # Step 2: SQL Agent (direct call)
        sql_results, tool_calls = non_a2a_sql_agent(query, plan, sql_llm)

        # Step 3: Response Agent (direct call)
        final_answer = non_a2a_response_agent(query, plan, sql_results, response_llm)

        end_time = time.time()

        # Estimate tokens
        total_chars = len(plan) + len(sql_results) + len(final_answer)
        total_tokens = total_chars // 4

        return {
            "response": final_answer,
            "latency": end_time - start_time,
            "tool_calls": tool_calls,
            "total_tokens": total_tokens,
            "error": None,
        }
    except Exception as e:
        end_time = time.time()
        return {
            "response": "",
            "latency": end_time - start_time,
            "tool_calls": 0,
            "total_tokens": 0,
            "error": str(e),
        }
def run_a2a(graph, query: str) -> dict:
    """Run query through the A2A multi-agent system."""
    result = run_a2a_query(graph, query, verbose=False)

    # Estimate tokens from agent messages
    total_chars = sum(len(str(msg.get("content", ""))) for msg in result.get("agent_messages", []))
    total_tokens = total_chars // 4

    return {
        "response": result.get("response", ""),
        "latency": result.get("latency", 0),
        "tool_calls": result.get("tool_calls", 0),
        "total_tokens": total_tokens,
        "agent_messages": result.get("agent_messages", []),
        "error": result.get("error"),
    }


# ============================================================================
# HELPERS
# ============================================================================

def load_test_questions(filepath: str = "test_questions.json") -> list:
    with open(filepath, "r") as f:
        return json.load(f)


def calculate_accuracy(response: str, question: dict) -> float:
    """Keyword-based accuracy (same logic as compare_agents.py)."""
    if not response:
        return 0.0
    response_lower = response.lower()
    keywords = question.get("keywords", [])
    if not keywords:
        return 0.5
    matches = sum(1 for kw in keywords if kw.lower() in response_lower)
    return matches / len(keywords)


def safe_mean(data, default=0):
    return statistics.mean(data) if data else default


def safe_median(data, default=0):
    return statistics.median(data) if data else default


def safe_stdev(data, default=0):
    return statistics.stdev(data) if len(data) > 1 else default


# ============================================================================
# BENCHMARK RUNNER
# ============================================================================

def run_benchmark(questions: list, verbose: bool = True) -> List[Dict]:
    """Run both 3-agent systems on all questions and collect results."""

    print("\n" + "=" * 70)
    print("   INITIALIZING AGENTS")
    print("=" * 70)

    print("\n[1/2] Non-A2A: 3-Agent Simple Pipeline (no A2A protocol)...")
    print("      ✓ Non-A2A pipeline ready (Planner + SQL + Response, direct calls)")

    print("\n[2/2] A2A: 3-Agent System (with A2A protocol)...")
    a2a_graph = build_a2a_graph()
    print("      ✓ A2A system ready (Agent Cards + Structured Messages)")

    results = []
    total = len(questions)

    print("\n" + "=" * 70)
    print(f"   RUNNING BENCHMARK ON {total} QUESTIONS")
    print(f"   Both systems use 3 agents: Planner → SQL Agent → Response Agent")
    print(f"   Difference: Non-A2A = direct calls | A2A = protocol + agent cards")
    print("=" * 70)

    for i, q in enumerate(questions, 1):
        question_id = q["id"]
        question_text = q["question"]
        category = q["category"]

        print(f"\n[{i}/{total}] Q{question_id}: {question_text[:60]}...")
        print(f"         Category: {category}")

        # --- Non-A2A (3 agents, simple pipeline) ---
        print("         Running Non-A2A (3-agent pipeline)...", end=" ", flush=True)
        na_result = run_non_a2a_pipeline(question_text)
        na_accuracy = calculate_accuracy(na_result["response"], q)
        print(f"Done ({na_result['latency']:.2f}s, acc={na_accuracy:.2f})")

        time.sleep(1)  # Rate limiting

        # --- A2A (3 agents, with protocol) ---
        print("         Running A2A (3-agent protocol).......", end=" ", flush=True)
        a2a_result = run_a2a(a2a_graph, question_text)
        a2a_accuracy = calculate_accuracy(a2a_result["response"], q)
        print(f"Done ({a2a_result['latency']:.2f}s, acc={a2a_accuracy:.2f})")

        results.append({
            "question_id": question_id,
            "category": category,
            "question": question_text,
            "expected_answer": q["expected_answer"],

            # Non-A2A metrics
            "na_response": na_result["response"][:500],
            "na_latency": round(na_result["latency"], 3),
            "na_tool_calls": na_result["tool_calls"],
            "na_accuracy": round(na_accuracy, 3),
            "na_total_tokens": na_result["total_tokens"],
            "na_error": na_result["error"],

            # A2A metrics
            "a2a_response": a2a_result["response"][:500],
            "a2a_latency": round(a2a_result["latency"], 3),
            "a2a_tool_calls": a2a_result["tool_calls"],
            "a2a_accuracy": round(a2a_accuracy, 3),
            "a2a_total_tokens": a2a_result["total_tokens"],
            "a2a_error": a2a_result["error"],
            "a2a_agent_messages": a2a_result.get("agent_messages", []),
        })

        time.sleep(1)

    return results


# ============================================================================
# OUTPUT: CSV
# ============================================================================

def save_csv(results: list, filepath: str = "a2a_benchmark_results.csv"):
    """Save results in the required CSV format."""
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["question", "agent_type", "latency", "accuracy", "total_tokens", "tool_calls"])

        for r in results:
            # Non-A2A row
            writer.writerow([
                r["question"],
                "Non-A2A",
                r["na_latency"],
                r["na_accuracy"],
                r["na_total_tokens"],
                r["na_tool_calls"],
            ])
            # A2A row
            writer.writerow([
                r["question"],
                "A2A",
                r["a2a_latency"],
                r["a2a_accuracy"],
                r["a2a_total_tokens"],
                r["a2a_tool_calls"],
            ])

    print(f"✓ CSV saved to {filepath}")


# ============================================================================
# OUTPUT: JSON TRACES
# ============================================================================

def save_traces(results: list, filepath: str = "a2a_benchmark_traces.json"):
    """Save full execution traces for both systems."""
    traces = {
        "generated": datetime.now().isoformat(),
        "total_questions": len(results),
        "traces": []
    }

    for r in results:
        traces["traces"].append({
            "question_id": r["question_id"],
            "question": r["question"],
            "category": r["category"],
            "expected_answer": r["expected_answer"],

            "non_a2a": {
                "agent_type": "Non-A2A",
                "response": r["na_response"],
                "latency": r["na_latency"],
                "accuracy": r["na_accuracy"],
                "tool_calls": r["na_tool_calls"],
                "total_tokens": r["na_total_tokens"],
                "error": r["na_error"],
            },

            "a2a": {
                "agent_type": "A2A",
                "response": r["a2a_response"],
                "latency": r["a2a_latency"],
                "accuracy": r["a2a_accuracy"],
                "tool_calls": r["a2a_tool_calls"],
                "total_tokens": r["a2a_total_tokens"],
                "error": r["a2a_error"],
                "agent_messages": r.get("a2a_agent_messages", []),
            },
        })

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(traces, f, indent=2, default=str)

    print(f"✓ JSON traces saved to {filepath}")


# ============================================================================
# OUTPUT: COMPARISON REPORT (Markdown)
# ============================================================================

def generate_report(results: list, filepath: str = "a2a_comparison_report.md"):
    """Generate comprehensive comparison report."""

    na_latencies = [r["na_latency"] for r in results]
    a2a_latencies = [r["a2a_latency"] for r in results]
    na_accuracies = [r["na_accuracy"] for r in results]
    a2a_accuracies = [r["a2a_accuracy"] for r in results]
    na_tokens = [r["na_total_tokens"] for r in results]
    a2a_tokens = [r["a2a_total_tokens"] for r in results]
    na_tools = [r["na_tool_calls"] for r in results]
    a2a_tools = [r["a2a_tool_calls"] for r in results]
    na_errors = sum(1 for r in results if r["na_error"] is not None)
    a2a_errors = sum(1 for r in results if r["a2a_error"] is not None)

    def winner(na_val, a2a_val, lower_better=True):
        if lower_better:
            return "Non-A2A 🏆" if na_val < a2a_val else "A2A 🏆" if a2a_val < na_val else "Tie"
        else:
            return "Non-A2A 🏆" if na_val > a2a_val else "A2A 🏆" if a2a_val > na_val else "Tie"

    report = f"""# A2A vs Non-A2A Agent Comparison Report

**Generated**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
**Test Questions**: {len(results)}
**Model**: {OLLAMA_MODEL} (Ollama)

---

## Executive Summary

| Metric | Non-A2A | A2A | Winner |
|--------|---------|-----|--------|
| Avg Latency (s) | {safe_mean(na_latencies):.2f} | {safe_mean(a2a_latencies):.2f} | {winner(safe_mean(na_latencies), safe_mean(a2a_latencies))} |
| Avg Accuracy | {safe_mean(na_accuracies):.2%} | {safe_mean(a2a_accuracies):.2%} | {winner(safe_mean(na_accuracies), safe_mean(a2a_accuracies), lower_better=False)} |
| Avg Tokens | {safe_mean(na_tokens):.0f} | {safe_mean(a2a_tokens):.0f} | {winner(safe_mean(na_tokens), safe_mean(a2a_tokens))} |
| Avg Tool Calls | {safe_mean(na_tools):.1f} | {safe_mean(a2a_tools):.1f} | {winner(safe_mean(na_tools), safe_mean(a2a_tools))} |
| Errors | {na_errors} | {a2a_errors} | {winner(na_errors, a2a_errors)} |

---

## Detailed Latency Statistics

| Statistic | Non-A2A | A2A |
|-----------|---------|-----|
| Mean | {safe_mean(na_latencies):.3f}s | {safe_mean(a2a_latencies):.3f}s |
| Median | {safe_median(na_latencies):.3f}s | {safe_median(a2a_latencies):.3f}s |
| Min | {min(na_latencies) if na_latencies else 0:.3f}s | {min(a2a_latencies) if a2a_latencies else 0:.3f}s |
| Max | {max(na_latencies) if na_latencies else 0:.3f}s | {max(a2a_latencies) if a2a_latencies else 0:.3f}s |
| Std Dev | {safe_stdev(na_latencies):.3f}s | {safe_stdev(a2a_latencies):.3f}s |
| Total | {sum(na_latencies):.1f}s | {sum(a2a_latencies):.1f}s |

---

## Accuracy by Category

| Category | Non-A2A | A2A |
|----------|---------|-----|
"""

    categories = {}
    for r in results:
        cat = r["category"]
        if cat not in categories:
            categories[cat] = {"na": [], "a2a": []}
        categories[cat]["na"].append(r["na_accuracy"])
        categories[cat]["a2a"].append(r["a2a_accuracy"])

    for cat, data in sorted(categories.items()):
        na_avg = safe_mean(data["na"])
        a2a_avg = safe_mean(data["a2a"])
        report += f"| {cat} | {na_avg:.2%} | {a2a_avg:.2%} |\n"

    report += """
---

## Per-Question Results

| Q# | Category | Non-A2A (Latency/Acc/Tools) | A2A (Latency/Acc/Tools) |
|----|----------|--------------------------|----------------------|
"""

    for r in results:
        na_info = f"{r['na_latency']:.1f}s / {r['na_accuracy']:.0%} / {r['na_tool_calls']}"
        a2a_info = f"{r['a2a_latency']:.1f}s / {r['a2a_accuracy']:.0%} / {r['a2a_tool_calls']}"
        report += f"| {r['question_id']} | {r['category'][:15]} | {na_info} | {a2a_info} |\n"

    # Analysis section
    latency_ratio = safe_mean(a2a_latencies) / safe_mean(na_latencies) if safe_mean(na_latencies) > 0 else 0
    token_ratio = safe_mean(a2a_tokens) / safe_mean(na_tokens) if safe_mean(na_tokens) > 0 else 0
    acc_diff = safe_mean(a2a_accuracies) - safe_mean(na_accuracies)

    report += f"""
---

## ⚖️ Analysis

### When does A2A perform better?
"""
    if acc_diff > 0:
        report += f"- **Accuracy**: A2A achieves {acc_diff*100:.1f}% higher accuracy on average, suggesting the specialized agents produce better results through task decomposition.\n"
    else:
        report += f"- A2A does not show accuracy improvements in this benchmark ({acc_diff*100:.1f}% difference).\n"

    a2a_better_cats = []
    for cat, data in categories.items():
        if safe_mean(data["a2a"]) > safe_mean(data["na"]):
            a2a_better_cats.append(cat)
    if a2a_better_cats:
        report += f"- A2A outperforms Non-A2A in these categories: {', '.join(a2a_better_cats)}\n"

    report += f"""
### When does A2A perform worse?
"""
    if latency_ratio > 1:
        report += f"- **Latency**: A2A is {latency_ratio:.1f}x slower due to 3 separate LLM calls (Planner + SQL Agent + Response Agent) plus the SQL Agent's multi-step tool-calling loop.\n"
    if token_ratio > 1:
        report += f"- **Token Usage**: A2A uses {token_ratio:.1f}x more tokens due to inter-agent message passing and repeated context in each agent's prompt.\n"

    report += f"""
### Trade-offs

| Dimension | Non-A2A | A2A |
|-----------|---------|-----|
| **Coordination Overhead** | None (single agent) | 3 agent handoffs + structured message passing |
| **Token Inflation** | Minimal (single prompt) | ~{token_ratio:.1f}x (each agent gets its own context) |
| **Latency Impact** | Single LLM chain | ~{latency_ratio:.1f}x (sequential agent calls) |
| **Separation of Concerns** | Monolithic | Clean: planning / execution / presentation |
| **Debuggability** | Harder (single opaque chain) | Easier (inspect each agent's output) |
| **Scalability** | Limited | Each agent independently upgradeable |

### Final Conclusion

"""
    if safe_mean(na_accuracies) >= safe_mean(a2a_accuracies) and safe_mean(na_latencies) <= safe_mean(a2a_latencies):
        report += """**For this specific use case (Chinook DB queries with a small 3B model), Non-A2A is the better choice.**

The A2A architecture introduces coordination overhead that doesn't pay off for relatively straightforward database queries. The single-agent approach is faster, uses fewer tokens, and achieves comparable or better accuracy.

**However, A2A would be valuable when:**
- Tasks require genuinely different expertise (e.g., one domain-specific agent + one general-purpose agent)
- The system needs to scale to handle multiple data sources with specialized agents
- Auditability and explainability are critical (each agent's reasoning is independently inspectable)
- Using larger models where the per-agent reasoning quality improvement outweighs the coordination cost
"""
    elif safe_mean(a2a_accuracies) > safe_mean(na_accuracies):
        report += f"""**A2A shows promise for this use case with {acc_diff*100:.1f}% better accuracy.**

The task decomposition into specialized agents improves result quality, though at the cost of {latency_ratio:.1f}x higher latency and {token_ratio:.1f}x more tokens. This trade-off may be worthwhile for accuracy-critical applications.

**Recommended approach:** Use A2A when accuracy matters more than speed; use Non-A2A for real-time/interactive scenarios.
"""
    else:
        report += """**Results are mixed.** Neither architecture decisively outperforms the other across all metrics. Choose based on your priority: Non-A2A for speed, A2A for modularity and debuggability.
"""

    report += f"""
---

*Report generated by benchmark_a2a.py on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}*
"""

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"✓ Report saved to {filepath}")


# ============================================================================
# PRINTED SUMMARY
# ============================================================================

def print_summary(results: list):
    """Print comparison summary to console."""
    na_latencies = [r["na_latency"] for r in results]
    a2a_latencies = [r["a2a_latency"] for r in results]
    na_accuracies = [r["na_accuracy"] for r in results]
    a2a_accuracies = [r["a2a_accuracy"] for r in results]
    na_tokens = [r["na_total_tokens"] for r in results]
    a2a_tokens = [r["a2a_total_tokens"] for r in results]

    print("\n" + "=" * 70)
    print("   📊 BENCHMARK SUMMARY: A2A vs Non-A2A")
    print("=" * 70)

    print(f"\n{'Metric':<25} {'Non-A2A':>12} {'A2A':>12} {'Diff':>12}")
    print("-" * 61)

    avg_na_lat = safe_mean(na_latencies)
    avg_a2a_lat = safe_mean(a2a_latencies)
    print(f"{'Avg Latency (s)':<25} {avg_na_lat:>12.2f} {avg_a2a_lat:>12.2f} {avg_a2a_lat - avg_na_lat:>+12.2f}")

    avg_na_acc = safe_mean(na_accuracies)
    avg_a2a_acc = safe_mean(a2a_accuracies)
    print(f"{'Avg Accuracy (%)':<25} {avg_na_acc*100:>11.1f}% {avg_a2a_acc*100:>11.1f}% {(avg_a2a_acc - avg_na_acc)*100:>+11.1f}%")

    avg_na_tok = safe_mean(na_tokens)
    avg_a2a_tok = safe_mean(a2a_tokens)
    print(f"{'Avg Tokens':<25} {avg_na_tok:>12.0f} {avg_a2a_tok:>12.0f} {avg_a2a_tok - avg_na_tok:>+12.0f}")

    avg_na_tools = safe_mean([r["na_tool_calls"] for r in results])
    avg_a2a_tools = safe_mean([r["a2a_tool_calls"] for r in results])
    print(f"{'Avg Tool Calls':<25} {avg_na_tools:>12.1f} {avg_a2a_tools:>12.1f} {avg_a2a_tools - avg_na_tools:>+12.1f}")

    na_errors = sum(1 for r in results if r["na_error"] is not None)
    a2a_errors = sum(1 for r in results if r["a2a_error"] is not None)
    print(f"{'Errors':<25} {na_errors:>12} {a2a_errors:>12} {a2a_errors - na_errors:>+12}")

    print("-" * 61)

    total_na = sum(na_latencies)
    total_a2a = sum(a2a_latencies)
    print(f"{'Total Time (s)':<25} {total_na:>12.1f} {total_a2a:>12.1f} {total_a2a - total_na:>+12.1f}")

    print("\n" + "=" * 70)

    # Quick verdict
    if avg_na_acc >= avg_a2a_acc and avg_na_lat <= avg_a2a_lat:
        print("  VERDICT: Non-A2A wins on both speed and accuracy")
    elif avg_a2a_acc > avg_na_acc and avg_a2a_lat > avg_na_lat:
        print("  VERDICT: A2A is more accurate but slower (trade-off)")
    elif avg_a2a_acc > avg_na_acc and avg_a2a_lat <= avg_na_lat:
        print("  VERDICT: A2A wins on both speed and accuracy")
    else:
        print("  VERDICT: Mixed results — choose based on priorities")

    print("=" * 70 + "\n")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("\n" + "=" * 70)
    print("   🔬 A2A vs NON-A2A BENCHMARK")
    print("   Chinook Music Database - 20 Questions")
    print("=" * 70)

    # Load questions
    print("\nLoading test questions...")
    questions = load_test_questions()
    print(f"✓ Loaded {len(questions)} questions")

    # Run benchmark
    results = run_benchmark(questions, verbose=True)

    # Save outputs
    print("\n" + "=" * 70)
    print("   SAVING RESULTS")
    print("=" * 70)

    save_csv(results)
    save_traces(results)
    generate_report(results)

    # Print summary
    print_summary(results)

    print("Files generated:")
    print("  - a2a_benchmark_results.csv  (CSV with per-question comparison)")
    print("  - a2a_benchmark_traces.json  (Full JSON execution traces)")
    print("  - a2a_comparison_report.md   (Markdown analysis report)")
    print()


if __name__ == "__main__":
    main()
