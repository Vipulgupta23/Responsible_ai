#!/usr/bin/env python3
"""
Test script for TracedReactAgent

Demonstrates end-to-end question execution with full tracing,
capturing reasoning steps, tool calls, and structured JSON output.
"""

import json
import sys
from traced_react_agent import (
    TracedReactAgent,
    print_trace_summary,
    ExecutionTrace
)


def test_single_question():
    """Test a single question with full tracing."""
    print("\n" + "=" * 70)
    print("TEST: Single Question Execution with Full Tracing")
    print("=" * 70 + "\n")
    
    # Create agent
    agent = TracedReactAgent(verbose=True)
    
    # Test question
    question = "How many rock albums are in the database?"
    print(f"Question: {question}\n")
    print("-" * 70)
    print("Executing with tracing enabled...")
    print("-" * 70 + "\n")
    
    # Execute with tracing
    response, trace = agent.execute_with_trace(question)
    
    # Print trace summary
    print_trace_summary(trace)
    
    # Save trace to file
    output_file = "execution_trace.json"
    with open(output_file, "w") as f:
        f.write(trace.to_json(indent=2))
    
    print(f"\n✅ Full trace saved to: {output_file}")
    
    return trace


def test_multiple_questions():
    """Test multiple questions and compare traces."""
    questions = [
        "How many artists are there?",
        "What are the top 3 genres by number of tracks?",
        "List the employees and their titles"
    ]
    
    print("\n" + "=" * 70)
    print("TEST: Multiple Questions Comparison")
    print("=" * 70 + "\n")
    
    agent = TracedReactAgent(verbose=False)  # Less verbose for batch
    traces = []
    
    for i, question in enumerate(questions, 1):
        print(f"\n[{i}/{len(questions)}] {question}")
        response, trace = agent.execute_with_trace(question)
        traces.append(trace)
        
        print(f"  Duration: {trace.total_duration_ms:.1f}ms")
        print(f"  LLM calls: {trace.metrics['total_llm_calls']}")
        print(f"  Tool calls: {trace.metrics['total_tool_calls']}")
        print(f"  Response: {response[:100]}...")
    
    # Save all traces
    all_traces = {
        "traces": [t.to_dict() for t in traces],
        "summary": {
            "total_questions": len(traces),
            "avg_duration_ms": sum(t.total_duration_ms for t in traces) / len(traces),
            "total_llm_calls": sum(t.metrics['total_llm_calls'] for t in traces),
            "total_tool_calls": sum(t.metrics['total_tool_calls'] for t in traces)
        }
    }
    
    output_file = "multi_execution_trace.json"
    with open(output_file, "w") as f:
        json.dump(all_traces, f, indent=2, default=str)
    
    print(f"\n✅ All traces saved to: {output_file}")
    
    return traces


def analyze_trace(trace: ExecutionTrace):
    """Detailed analysis of a trace for debugging."""
    print("\n" + "=" * 70)
    print("DETAILED TRACE ANALYSIS")
    print("=" * 70)
    
    # Step breakdown
    step_types = {}
    for step in trace.steps:
        step_types[step.step_type] = step_types.get(step.step_type, 0) + 1
    
    print("\nStep Type Distribution:")
    for stype, count in step_types.items():
        print(f"  {stype}: {count}")
    
    # Tool usage analysis
    print("\nTool Usage:")
    tool_steps = [s for s in trace.steps if s.step_type == "tool_call"]
    for step in tool_steps:
        tool_name = step.input_data.get("tool_name", "unknown")
        duration = step.duration_ms or 0
        print(f"  {tool_name}: {duration:.1f}ms")
        if "args" in step.input_data:
            args = step.input_data["args"]
            if isinstance(args, dict) and args:
                for k, v in args.items():
                    v_str = str(v)[:50]
                    print(f"    {k}: {v_str}")
    
    # State transitions
    print(f"\nState Snapshots: {len(trace.state_snapshots)}")
    for i, snapshot in enumerate(trace.state_snapshots):
        print(f"  [{i}] Chain: {snapshot.get('chain', 'unknown')}, Messages: {snapshot.get('message_count', 0)}")
    
    # Timing analysis
    print("\nTiming Analysis:")
    llm_steps = [s for s in trace.steps if s.step_type == "llm_call" and s.duration_ms]
    if llm_steps:
        print(f"  LLM calls: {len(llm_steps)}")
        print(f"  Total LLM time: {sum(s.duration_ms for s in llm_steps):.1f}ms")
        print(f"  Avg LLM time: {sum(s.duration_ms for s in llm_steps)/len(llm_steps):.1f}ms")
    
    if tool_steps:
        print(f"  Tool calls: {len(tool_steps)}")
        total_tool_time = sum(s.duration_ms or 0 for s in tool_steps)
        print(f"  Total tool time: {total_tool_time:.1f}ms")
    
    print("=" * 70 + "\n")


if __name__ == "__main__":
    # Run single question test
    trace = test_single_question()
    
    # Detailed analysis
    analyze_trace(trace)
    
    # Uncomment to run multiple questions test
    # test_multiple_questions()
    
    print("\n✅ All tests completed successfully!")
