"""
Comparison Framework: StateGraph vs ReactAgent
Runs both agents on 20 test questions and compares metrics.
"""

import json
import time
import csv
import re
from datetime import datetime
from typing import Optional
import statistics

from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

# Import both agent implementations
from state import build_graph as build_stategraph_agent
from react_agent import create_melody_react_agent


def load_test_questions(filepath: str = "test_questions.json") -> list:
    """Load test questions from JSON file."""
    with open(filepath, "r") as f:
        return json.load(f)


def calculate_accuracy(response: str, question: dict) -> float:
    """
    Calculate accuracy score based on keyword matching.
    Returns a score between 0.0 and 1.0
    """
    if not response:
        return 0.0
    
    response_lower = response.lower()
    keywords = question.get("keywords", [])
    
    if not keywords:
        return 0.5  # No keywords to check, neutral score
    
    matches = sum(1 for kw in keywords if kw.lower() in response_lower)
    return matches / len(keywords)


def run_stategraph_agent(agent, query: str) -> dict:
    """Run a query through the StateGraph agent and collect metrics."""
    start_time = time.time()
    
    try:
        result = agent.invoke({"messages": [HumanMessage(content=query)]})
        end_time = time.time()
        
        messages = result.get("messages", [])
        
        # Count tool calls
        tool_call_count = 0
        for msg in messages:
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                tool_call_count += len(msg.tool_calls)
        
        # Get final response
        final_response = ""
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                final_response = msg.content
                break
        
        return {
            "response": final_response,
            "latency": end_time - start_time,
            "tool_calls": tool_call_count,
            "step_count": len(messages),
            "error": None
        }
    except Exception as e:
        end_time = time.time()
        return {
            "response": "",
            "latency": end_time - start_time,
            "tool_calls": 0,
            "step_count": 0,
            "error": str(e)
        }


def run_react_agent(agent, query: str) -> dict:
    """Run a query through the ReactAgent and collect metrics."""
    start_time = time.time()
    
    try:
        result = agent.invoke({"messages": [HumanMessage(content=query)]})
        end_time = time.time()
        
        messages = result.get("messages", [])
        
        # Count tool calls
        tool_call_count = 0
        for msg in messages:
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                tool_call_count += len(msg.tool_calls)
        
        # Get final response
        final_response = ""
        for msg in reversed(messages):
            if isinstance(msg, AIMessage) and msg.content:
                final_response = msg.content
                break
        
        return {
            "response": final_response,
            "latency": end_time - start_time,
            "tool_calls": tool_call_count,
            "step_count": len(messages),
            "error": None
        }
    except Exception as e:
        end_time = time.time()
        return {
            "response": "",
            "latency": end_time - start_time,
            "tool_calls": 0,
            "step_count": 0,
            "error": str(e)
        }


def run_comparison(questions: list, verbose: bool = True) -> list:
    """Run both agents on all questions and collect results."""
    
    print("\n" + "=" * 70)
    print("   INITIALIZING AGENTS")
    print("=" * 70)
    
    print("\n[1/2] Building StateGraph agent...")
    stategraph_agent = build_stategraph_agent()
    print("      ✓ StateGraph agent ready")
    
    print("\n[2/2] Creating ReactAgent...")
    react_agent = create_melody_react_agent()
    print("      ✓ ReactAgent ready")
    
    results = []
    total = len(questions)
    
    print("\n" + "=" * 70)
    print(f"   RUNNING COMPARISON ON {total} QUESTIONS")
    print("=" * 70)
    
    for i, q in enumerate(questions, 1):
        question_id = q["id"]
        question_text = q["question"]
        category = q["category"]
        
        print(f"\n[{i}/{total}] Q{question_id}: {question_text[:50]}...")
        print(f"         Category: {category}")
        
        # Run StateGraph
        print("         Running StateGraph...", end=" ", flush=True)
        sg_result = run_stategraph_agent(stategraph_agent, question_text)
        sg_accuracy = calculate_accuracy(sg_result["response"], q)
        print(f"Done ({sg_result['latency']:.2f}s, acc={sg_accuracy:.2f})")
        
        # Small delay to avoid rate limiting
        time.sleep(1)
        
        # Run ReactAgent
        print("         Running ReactAgent...", end=" ", flush=True)
        ra_result = run_react_agent(react_agent, question_text)
        ra_accuracy = calculate_accuracy(ra_result["response"], q)
        print(f"Done ({ra_result['latency']:.2f}s, acc={ra_accuracy:.2f})")
        
        results.append({
            "question_id": question_id,
            "category": category,
            "question": question_text,
            "expected_answer": q["expected_answer"],
            
            # StateGraph metrics
            "sg_response": sg_result["response"][:500],
            "sg_latency": round(sg_result["latency"], 3),
            "sg_tool_calls": sg_result["tool_calls"],
            "sg_steps": sg_result["step_count"],
            "sg_accuracy": round(sg_accuracy, 3),
            "sg_error": sg_result["error"],
            
            # ReactAgent metrics
            "ra_response": ra_result["response"][:500],
            "ra_latency": round(ra_result["latency"], 3),
            "ra_tool_calls": ra_result["tool_calls"],
            "ra_steps": ra_result["step_count"],
            "ra_accuracy": round(ra_accuracy, 3),
            "ra_error": ra_result["error"],
        })
        
        # Small delay between questions
        time.sleep(1)
    
    return results


def save_results_csv(results: list, filepath: str = "comparison_results.csv"):
    """Save raw results to CSV."""
    if not results:
        return
    
    fieldnames = results[0].keys()
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    
    print(f"\n✓ Results saved to {filepath}")


def save_stategraph_csv(results: list, filepath: str = "stategraph_results.csv"):
    """Save StateGraph-specific results to CSV with comprehensive statistics."""
    if not results:
        return
    
    # Helper functions for safe statistics
    def safe_mean(data, default=0):
        return statistics.mean(data) if data else default
    
    def safe_median(data, default=0):
        return statistics.median(data) if data else default
    
    def safe_min(data, default=0):
        return min(data) if data else default
    
    def safe_max(data, default=0):
        return max(data) if data else default
    
    def safe_stdev(data, default=0):
        return statistics.stdev(data) if len(data) > 1 else default
    
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        
        # Header section
        writer.writerow(["=" * 80])
        writer.writerow(["STATEGRAPH AGENT - DETAILED RESULTS"])
        writer.writerow([f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"])
        writer.writerow([f"Total Questions: {len(results)}"])
        writer.writerow(["=" * 80])
        writer.writerow([])
        
        # Per-question results header
        writer.writerow(["QUESTION DATA"])
        writer.writerow(["Q#", "Category", "Question", "Expected Answer", "Response", 
                         "Latency (s)", "Tool Calls", "Steps", "Accuracy", "Error"])
        
        # Per-question data
        latencies = []
        accuracies = []
        tool_calls = []
        steps = []
        errors = 0
        
        for r in results:
            writer.writerow([
                r["question_id"],
                r["category"],
                r["question"][:100],
                r["expected_answer"][:50],
                r["sg_response"][:100] if r["sg_response"] else "",
                r["sg_latency"],
                r["sg_tool_calls"],
                r["sg_steps"],
                f"{r['sg_accuracy']:.2%}",
                r["sg_error"] if r["sg_error"] else ""
            ])
            latencies.append(r["sg_latency"])
            accuracies.append(r["sg_accuracy"])
            tool_calls.append(r["sg_tool_calls"])
            steps.append(r["sg_steps"])
            if r["sg_error"]:
                errors += 1
        
        writer.writerow([])
        writer.writerow(["=" * 80])
        writer.writerow(["SUMMARY STATISTICS"])
        writer.writerow(["=" * 80])
        writer.writerow([])
        
        # Latency statistics
        writer.writerow(["LATENCY STATISTICS"])
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Average Latency", f"{safe_mean(latencies):.3f}s"])
        writer.writerow(["Median Latency", f"{safe_median(latencies):.3f}s"])
        writer.writerow(["Min Latency", f"{safe_min(latencies):.3f}s"])
        writer.writerow(["Max Latency", f"{safe_max(latencies):.3f}s"])
        writer.writerow(["Std Dev Latency", f"{safe_stdev(latencies):.3f}s"])
        writer.writerow(["Total Latency", f"{sum(latencies):.3f}s"])
        writer.writerow([])
        
        # Accuracy statistics
        writer.writerow(["ACCURACY STATISTICS"])
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Average Accuracy", f"{safe_mean(accuracies):.2%}"])
        writer.writerow(["Median Accuracy", f"{safe_median(accuracies):.2%}"])
        writer.writerow(["Min Accuracy", f"{safe_min(accuracies):.2%}"])
        writer.writerow(["Max Accuracy", f"{safe_max(accuracies):.2%}"])
        writer.writerow(["Std Dev Accuracy", f"{safe_stdev(accuracies):.3f}"])
        writer.writerow(["Questions with 100% Accuracy", sum(1 for a in accuracies if a == 1.0)])
        writer.writerow(["Questions with 0% Accuracy", sum(1 for a in accuracies if a == 0.0)])
        writer.writerow([])
        
        # Tool usage statistics
        writer.writerow(["TOOL USAGE STATISTICS"])
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Average Tool Calls", f"{safe_mean(tool_calls):.2f}"])
        writer.writerow(["Median Tool Calls", f"{safe_median(tool_calls):.1f}"])
        writer.writerow(["Min Tool Calls", safe_min(tool_calls)])
        writer.writerow(["Max Tool Calls", safe_max(tool_calls)])
        writer.writerow(["Total Tool Calls", sum(tool_calls)])
        writer.writerow([])
        
        # Steps statistics
        writer.writerow(["STEP STATISTICS"])
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Average Steps", f"{safe_mean(steps):.2f}"])
        writer.writerow(["Median Steps", f"{safe_median(steps):.1f}"])
        writer.writerow(["Min Steps", safe_min(steps)])
        writer.writerow(["Max Steps", safe_max(steps)])
        writer.writerow([])
        
        # Error statistics
        writer.writerow(["ERROR STATISTICS"])
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Total Errors", errors])
        writer.writerow(["Error Rate", f"{errors/len(results)*100:.1f}%"])
        writer.writerow(["Success Rate", f"{(len(results)-errors)/len(results)*100:.1f}%"])
        writer.writerow([])
        
        # Category-wise breakdown
        writer.writerow(["=" * 80])
        writer.writerow(["CATEGORY-WISE BREAKDOWN"])
        writer.writerow(["=" * 80])
        writer.writerow(["Category", "Count", "Avg Latency", "Avg Accuracy", "Avg Tool Calls"])
        
        categories = {}
        for r in results:
            cat = r["category"]
            if cat not in categories:
                categories[cat] = {"latencies": [], "accuracies": [], "tool_calls": []}
            categories[cat]["latencies"].append(r["sg_latency"])
            categories[cat]["accuracies"].append(r["sg_accuracy"])
            categories[cat]["tool_calls"].append(r["sg_tool_calls"])
        
        for cat, data in sorted(categories.items()):
            writer.writerow([
                cat,
                len(data["latencies"]),
                f"{safe_mean(data['latencies']):.3f}s",
                f"{safe_mean(data['accuracies']):.2%}",
                f"{safe_mean(data['tool_calls']):.1f}"
            ])
        
        writer.writerow([])
        writer.writerow(["=" * 80])
        writer.writerow(["FINAL SUMMARY"])
        writer.writerow(["=" * 80])
        writer.writerow([f"StateGraph processed {len(results)} questions"])
        writer.writerow([f"Overall Performance Score: {safe_mean(accuracies)*100:.1f}%"])
        writer.writerow([f"Average Response Time: {safe_mean(latencies):.2f}s"])
        writer.writerow([f"Reliability: {(len(results)-errors)/len(results)*100:.1f}%"])
    
    print(f"✓ StateGraph results saved to {filepath}")


def save_react_agent_csv(results: list, filepath: str = "react_agent_results.csv"):
    """Save ReactAgent-specific results to CSV with comprehensive statistics."""
    if not results:
        return
    
    # Helper functions for safe statistics
    def safe_mean(data, default=0):
        return statistics.mean(data) if data else default
    
    def safe_median(data, default=0):
        return statistics.median(data) if data else default
    
    def safe_min(data, default=0):
        return min(data) if data else default
    
    def safe_max(data, default=0):
        return max(data) if data else default
    
    def safe_stdev(data, default=0):
        return statistics.stdev(data) if len(data) > 1 else default
    
    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        
        # Header section
        writer.writerow(["=" * 80])
        writer.writerow(["REACT AGENT (LangGraph + LangChain) - DETAILED RESULTS"])
        writer.writerow([f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"])
        writer.writerow([f"Total Questions: {len(results)}"])
        writer.writerow(["=" * 80])
        writer.writerow([])
        
        # Per-question results header
        writer.writerow(["QUESTION DATA"])
        writer.writerow(["Q#", "Category", "Question", "Expected Answer", "Response", 
                         "Latency (s)", "Tool Calls", "Steps", "Accuracy", "Error"])
        
        # Per-question data
        latencies = []
        accuracies = []
        tool_calls = []
        steps = []
        errors = 0
        
        for r in results:
            writer.writerow([
                r["question_id"],
                r["category"],
                r["question"][:100],
                r["expected_answer"][:50],
                r["ra_response"][:100] if r["ra_response"] else "",
                r["ra_latency"],
                r["ra_tool_calls"],
                r["ra_steps"],
                f"{r['ra_accuracy']:.2%}",
                r["ra_error"] if r["ra_error"] else ""
            ])
            latencies.append(r["ra_latency"])
            accuracies.append(r["ra_accuracy"])
            tool_calls.append(r["ra_tool_calls"])
            steps.append(r["ra_steps"])
            if r["ra_error"]:
                errors += 1
        
        writer.writerow([])
        writer.writerow(["=" * 80])
        writer.writerow(["SUMMARY STATISTICS"])
        writer.writerow(["=" * 80])
        writer.writerow([])
        
        # Latency statistics
        writer.writerow(["LATENCY STATISTICS"])
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Average Latency", f"{safe_mean(latencies):.3f}s"])
        writer.writerow(["Median Latency", f"{safe_median(latencies):.3f}s"])
        writer.writerow(["Min Latency", f"{safe_min(latencies):.3f}s"])
        writer.writerow(["Max Latency", f"{safe_max(latencies):.3f}s"])
        writer.writerow(["Std Dev Latency", f"{safe_stdev(latencies):.3f}s"])
        writer.writerow(["Total Latency", f"{sum(latencies):.3f}s"])
        writer.writerow([])
        
        # Accuracy statistics
        writer.writerow(["ACCURACY STATISTICS"])
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Average Accuracy", f"{safe_mean(accuracies):.2%}"])
        writer.writerow(["Median Accuracy", f"{safe_median(accuracies):.2%}"])
        writer.writerow(["Min Accuracy", f"{safe_min(accuracies):.2%}"])
        writer.writerow(["Max Accuracy", f"{safe_max(accuracies):.2%}"])
        writer.writerow(["Std Dev Accuracy", f"{safe_stdev(accuracies):.3f}"])
        writer.writerow(["Questions with 100% Accuracy", sum(1 for a in accuracies if a == 1.0)])
        writer.writerow(["Questions with 0% Accuracy", sum(1 for a in accuracies if a == 0.0)])
        writer.writerow([])
        
        # Tool usage statistics
        writer.writerow(["TOOL USAGE STATISTICS"])
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Average Tool Calls", f"{safe_mean(tool_calls):.2f}"])
        writer.writerow(["Median Tool Calls", f"{safe_median(tool_calls):.1f}"])
        writer.writerow(["Min Tool Calls", safe_min(tool_calls)])
        writer.writerow(["Max Tool Calls", safe_max(tool_calls)])
        writer.writerow(["Total Tool Calls", sum(tool_calls)])
        writer.writerow([])
        
        # Steps statistics
        writer.writerow(["STEP STATISTICS"])
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Average Steps", f"{safe_mean(steps):.2f}"])
        writer.writerow(["Median Steps", f"{safe_median(steps):.1f}"])
        writer.writerow(["Min Steps", safe_min(steps)])
        writer.writerow(["Max Steps", safe_max(steps)])
        writer.writerow([])
        
        # Error statistics
        writer.writerow(["ERROR STATISTICS"])
        writer.writerow(["Metric", "Value"])
        writer.writerow(["Total Errors", errors])
        writer.writerow(["Error Rate", f"{errors/len(results)*100:.1f}%"])
        writer.writerow(["Success Rate", f"{(len(results)-errors)/len(results)*100:.1f}%"])
        writer.writerow([])
        
        # Category-wise breakdown
        writer.writerow(["=" * 80])
        writer.writerow(["CATEGORY-WISE BREAKDOWN"])
        writer.writerow(["=" * 80])
        writer.writerow(["Category", "Count", "Avg Latency", "Avg Accuracy", "Avg Tool Calls"])
        
        categories = {}
        for r in results:
            cat = r["category"]
            if cat not in categories:
                categories[cat] = {"latencies": [], "accuracies": [], "tool_calls": []}
            categories[cat]["latencies"].append(r["ra_latency"])
            categories[cat]["accuracies"].append(r["ra_accuracy"])
            categories[cat]["tool_calls"].append(r["ra_tool_calls"])
        
        for cat, data in sorted(categories.items()):
            writer.writerow([
                cat,
                len(data["latencies"]),
                f"{safe_mean(data['latencies']):.3f}s",
                f"{safe_mean(data['accuracies']):.2%}",
                f"{safe_mean(data['tool_calls']):.1f}"
            ])
        
        writer.writerow([])
        writer.writerow(["=" * 80])
        writer.writerow(["FINAL SUMMARY"])
        writer.writerow(["=" * 80])
        writer.writerow([f"ReactAgent processed {len(results)} questions"])
        writer.writerow([f"Overall Performance Score: {safe_mean(accuracies)*100:.1f}%"])
        writer.writerow([f"Average Response Time: {safe_mean(latencies):.2f}s"])
        writer.writerow([f"Reliability: {(len(results)-errors)/len(results)*100:.1f}%"])
    
    print(f"✓ ReactAgent results saved to {filepath}")


def generate_summary(results: list, filepath: str = "comparison_summary.md"):
    """Generate a markdown summary of the comparison."""
    
    # Helper functions for safe statistics
    def safe_mean(data, default=0):
        return statistics.mean(data) if data else default
    
    def safe_median(data, default=0):
        return statistics.median(data) if data else default
    
    def safe_min(data, default=0):
        return min(data) if data else default
    
    def safe_max(data, default=0):
        return max(data) if data else default
    
    def safe_stdev(data, default=0):
        return statistics.stdev(data) if len(data) > 1 else default
    
    # Calculate aggregate metrics - include all latencies, not just non-error ones
    sg_latencies = [r["sg_latency"] for r in results]
    ra_latencies = [r["ra_latency"] for r in results]
    
    sg_accuracies = [r["sg_accuracy"] for r in results]
    ra_accuracies = [r["ra_accuracy"] for r in results]
    
    sg_tool_calls = [r["sg_tool_calls"] for r in results]
    ra_tool_calls = [r["ra_tool_calls"] for r in results]
    
    sg_errors = sum(1 for r in results if r["sg_error"] is not None)
    ra_errors = sum(1 for r in results if r["ra_error"] is not None)
    
    # Determine winners for each metric
    def determine_winner(sg_val, ra_val, lower_is_better=True):
        if lower_is_better:
            if sg_val < ra_val:
                return "StateGraph", sg_val - ra_val
            elif ra_val < sg_val:
                return "ReactAgent", ra_val - sg_val
        else:
            if sg_val > ra_val:
                return "StateGraph", sg_val - ra_val
            elif ra_val > sg_val:
                return "ReactAgent", ra_val - sg_val
        return "Tie", 0
    
    summary = f"""# StateGraph vs ReactAgent Comparison Results

**Generated**: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  
**Test Questions**: {len(results)}  
**Model**: qwen2.5:3b (Ollama)

---

## Executive Summary

| Metric | StateGraph | ReactAgent | Winner |
|--------|------------|------------|--------|
| Avg Latency (s) | {safe_mean(sg_latencies):.2f} | {safe_mean(ra_latencies):.2f} | {"StateGraph 🏆" if safe_mean(sg_latencies) < safe_mean(ra_latencies) else "ReactAgent 🏆" if safe_mean(ra_latencies) < safe_mean(sg_latencies) else "Tie"} |
| Median Latency (s) | {safe_median(sg_latencies):.2f} | {safe_median(ra_latencies):.2f} | {"StateGraph 🏆" if safe_median(sg_latencies) < safe_median(ra_latencies) else "ReactAgent 🏆" if safe_median(ra_latencies) < safe_median(sg_latencies) else "Tie"} |
| Avg Accuracy | {safe_mean(sg_accuracies):.2%} | {safe_mean(ra_accuracies):.2%} | {"StateGraph 🏆" if safe_mean(sg_accuracies) > safe_mean(ra_accuracies) else "ReactAgent 🏆" if safe_mean(ra_accuracies) > safe_mean(sg_accuracies) else "Tie"} |
| Avg Tool Calls | {safe_mean(sg_tool_calls):.1f} | {safe_mean(ra_tool_calls):.1f} | {"StateGraph 🏆" if safe_mean(sg_tool_calls) < safe_mean(ra_tool_calls) else "ReactAgent 🏆" if safe_mean(ra_tool_calls) < safe_mean(sg_tool_calls) else "Tie"} |
| Error Count | {sg_errors} | {ra_errors} | {"StateGraph 🏆" if sg_errors < ra_errors else "ReactAgent 🏆" if ra_errors < sg_errors else "Tie"} |

---

## Detailed Metrics

### Latency Statistics

| Statistic | StateGraph | ReactAgent |
|-----------|------------|------------|
| Mean | {safe_mean(sg_latencies):.3f}s | {safe_mean(ra_latencies):.3f}s |
| Median | {safe_median(sg_latencies):.3f}s | {safe_median(ra_latencies):.3f}s |
| Min | {safe_min(sg_latencies):.3f}s | {safe_min(ra_latencies):.3f}s |
| Max | {safe_max(sg_latencies):.3f}s | {safe_max(ra_latencies):.3f}s |
| Std Dev | {safe_stdev(sg_latencies):.3f}s | {safe_stdev(ra_latencies):.3f}s |

### Accuracy by Category

| Category | StateGraph | ReactAgent |
|----------|------------|------------|
"""
    
    # Group by category
    categories = {}
    for r in results:
        cat = r["category"]
        if cat not in categories:
            categories[cat] = {"sg": [], "ra": []}
        categories[cat]["sg"].append(r["sg_accuracy"])
        categories[cat]["ra"].append(r["ra_accuracy"])
    
    for cat, data in sorted(categories.items()):
        sg_avg = statistics.mean(data["sg"])
        ra_avg = statistics.mean(data["ra"])
        summary += f"| {cat} | {sg_avg:.2%} | {ra_avg:.2%} |\n"
    
    summary += """
---

## Per-Question Results

| Q# | Category | StateGraph | ReactAgent |
|----|----------|------------|------------|
|    |          | Latency / Accuracy / Tools | Latency / Accuracy / Tools |
"""
    
    for r in results:
        sg_info = f"{r['sg_latency']:.1f}s / {r['sg_accuracy']:.0%} / {r['sg_tool_calls']}"
        ra_info = f"{r['ra_latency']:.1f}s / {r['ra_accuracy']:.0%} / {r['ra_tool_calls']}"
        summary += f"| {r['question_id']} | {r['category'][:15]} | {sg_info} | {ra_info} |\n"
    
    summary += """
---

## Conclusions

### Latency
"""
    
    if safe_mean(sg_latencies) < safe_mean(ra_latencies) and safe_mean(ra_latencies) > 0:
        diff = ((safe_mean(ra_latencies) - safe_mean(sg_latencies)) / safe_mean(ra_latencies)) * 100
        summary += f"- **StateGraph is {diff:.1f}% faster** on average\n"
    elif safe_mean(ra_latencies) < safe_mean(sg_latencies) and safe_mean(sg_latencies) > 0:
        diff = ((safe_mean(sg_latencies) - safe_mean(ra_latencies)) / safe_mean(sg_latencies)) * 100
        summary += f"- **ReactAgent is {diff:.1f}% faster** on average\n"
    else:
        summary += "- Both agents have similar latency\n"
    
    summary += """
### Accuracy
"""
    
    if safe_mean(sg_accuracies) > safe_mean(ra_accuracies):
        diff = (safe_mean(sg_accuracies) - safe_mean(ra_accuracies)) * 100
        summary += f"- **StateGraph is {diff:.1f}% more accurate** on average\n"
    elif safe_mean(ra_accuracies) > safe_mean(sg_accuracies):
        diff = (safe_mean(ra_accuracies) - safe_mean(sg_accuracies)) * 100
        summary += f"- **ReactAgent is {diff:.1f}% more accurate** on average\n"
    else:
        summary += "- Both agents have similar accuracy\n"
    
    summary += """
### Tool Efficiency
"""
    
    if safe_mean(sg_tool_calls) < safe_mean(ra_tool_calls):
        summary += f"- StateGraph uses fewer tool calls on average ({safe_mean(sg_tool_calls):.1f} vs {safe_mean(ra_tool_calls):.1f})\n"
    elif safe_mean(ra_tool_calls) < safe_mean(sg_tool_calls):
        summary += f"- ReactAgent uses fewer tool calls on average ({safe_mean(ra_tool_calls):.1f} vs {safe_mean(sg_tool_calls):.1f})\n"
    else:
        summary += "- Both agents use similar number of tool calls\n"
    
    summary += """
---

## Recommendations

Based on the comparison results:

1. **For latency-critical applications**: Use the faster agent
2. **For accuracy-critical applications**: Use the more accurate agent
3. **For maintainability**: StateGraph offers more control over the agent flow, while ReactAgent provides simpler setup

---

*Report generated by compare_agents.py*
"""
    
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(summary)
    
    print(f"✓ Summary saved to {filepath}")


def main():
    """Main entry point for the comparison."""
    print("\n" + "=" * 70)
    print("   STATEGRAPH vs REACTAGENT COMPARISON")
    print("   Chinook Music Database Assistant")
    print("=" * 70)
    
    # Load questions
    print("\nLoading test questions...")
    questions = load_test_questions()
    print(f"✓ Loaded {len(questions)} questions")
    
    # Run comparison
    results = run_comparison(questions, verbose=True)
    
    # Save results
    print("\n" + "=" * 70)
    print("   SAVING RESULTS")
    print("=" * 70)
    
    save_results_csv(results)
    save_stategraph_csv(results)
    save_react_agent_csv(results)
    generate_summary(results)
    
    print("\n" + "=" * 70)
    print("   COMPARISON COMPLETE")
    print("=" * 70)
    print("\nFiles generated:")
    print("  - comparison_results.csv (raw data)")
    print("  - stategraph_results.csv (StateGraph detailed report)")
    print("  - react_agent_results.csv (ReactAgent detailed report)")
    print("  - comparison_summary.md (analysis report)")
    print("\n")


if __name__ == "__main__":
    main()
