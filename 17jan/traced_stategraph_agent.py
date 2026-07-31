"""
Traced StateGraph Implementation with Full Execution Tracing

Provides comprehensive end-to-end tracing for LangGraph StateGraph agent executions,
capturing reasoning steps, tool invocations, state transitions, and metrics
in a structured JSON format matching the ReactAgent trace format.
"""

import json
import time
import uuid
import csv
import sqlite3
import operator
from dataclasses import dataclass, field
from typing import Annotated, Any, Dict, List, Optional, TypedDict
from datetime import datetime

from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

# CONFIG
DATABASE_PATH = "Chinook.db"
OLLAMA_MODEL = "qwen2.5:3b"

SYSTEM_PROMPT = """You are Melody, a friendly AI music store assistant with access to the Chinook digital music store database.

IMPORTANT: When answering questions about the database, follow this process:
1. FIRST use `list_tables` to see what tables are available
2. THEN use `get_schema` to understand the structure of relevant tables
3. FINALLY use `execute_sql` to query the data
4. ONLY answer questions related to the Chinook music database. For any other questions (general knowledge, math, science, current events, etc.), politely decline and redirect the user to ask about music data. Greetings are allowed.

SQL BEST PRACTICES:
- When counting unique items (like albums, artists), ALWAYS use COUNT(DISTINCT column_name)
- Album table does NOT have GenreId - Genre is linked through Track table
- To count albums by genre: JOIN Album -> Track -> Genre (through Track table)
- Include ALL items mentioned by the user in WHERE clauses
- Verify column names from schema before writing SQL

DATABASE RELATIONSHIPS:
- Album.AlbumId -> Track.AlbumId (one album has many tracks)
- Track.GenreId -> Genre.GenreId (each track has one genre)
- Artist.ArtistId -> Album.ArtistId (one artist has many albums)
- Customer.CustomerId -> Invoice.CustomerId
- Invoice.InvoiceId -> InvoiceLine.InvoiceId
- Track.TrackId -> InvoiceLine.TrackId

Available tools:
- list_tables: Lists all tables in the database
- get_schema: Gets the schema (columns, types, sample data) for specific tables
- execute_sql: Executes SQL queries on the database

Be friendly and musical!"""


# ============================================================================
# TOOLS
# ============================================================================

@tool
def list_tables() -> str:
    """List all tables in the Chinook database. Use this FIRST to discover available tables."""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;")
        tables = [row[0] for row in cursor.fetchall()]
        conn.close()
        return ", ".join(tables)
    except Exception as e:
        return f"Error listing tables: {e}"


@tool
def get_schema(table_names: str) -> str:
    """Get schema information for specified tables."""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        tables = [t.strip() for t in table_names.split(",")]
        result = ""
        for table in tables:
            cursor.execute(f"PRAGMA table_info({table});")
            columns = cursor.fetchall()
            if not columns:
                result += f"\nTable '{table}' not found.\n"
                continue
            result += f"\n\nCREATE TABLE \"{table}\" (\n"
            col_defs = []
            for col in columns:
                col_name, col_type = col[1], col[2]
                col_defs.append(f'\t"{col_name}" {col_type or "TEXT"}')
            result += ",\n".join(col_defs) + "\n)\n"
            cursor.execute(f"SELECT * FROM {table} LIMIT 3;")
            rows = cursor.fetchall()
            col_names = [col[1] for col in columns]
            result += f"\n/* 3 rows: {', '.join(col_names)} */\n"
        conn.close()
        return result
    except Exception as e:
        return f"Error getting schema: {e}"


@tool
def execute_sql(query: str) -> str:
    """Execute SQL query on the Chinook database."""
    try:
        conn = sqlite3.connect(DATABASE_PATH)
        cursor = conn.cursor()
        cursor.execute(query)
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        rows = cursor.fetchall()[:30]
        conn.close()
        if not rows:
            return "No results found."
        result = " | ".join(columns) + "\n" + "-" * 50 + "\n"
        for row in rows:
            result += " | ".join(str(v)[:30] for v in row) + "\n"
        return result
    except Exception as e:
        return f"SQL Error: {e}"


TOOLS = [list_tables, get_schema, execute_sql]
TOOL_MAP = {"list_tables": list_tables, "get_schema": get_schema, "execute_sql": execute_sql}


# ============================================================================
# TRACE DATA MODELS
# ============================================================================

@dataclass
class StateGraphTrace:
    """Complete execution trace for StateGraph agent."""
    trace_id: str
    question: str
    start_time: float
    end_time: Optional[float] = None
    total_duration_ms: Optional[float] = None
    
    # Detailed tracking
    llm_calls: List[Dict] = field(default_factory=list)
    tool_calls: List[Dict] = field(default_factory=list)
    node_executions: List[Dict] = field(default_factory=list)
    edges_traversed: List[str] = field(default_factory=list)
    
    final_output: str = ""
    error: Optional[str] = None
    
    def add_llm_call(self, duration_ms: float, input_chars: int, output_chars: int, tool_calls: List = None):
        self.llm_calls.append({
            "call_id": len(self.llm_calls) + 1,
            "timestamp": datetime.now().isoformat(),
            "duration_ms": round(duration_ms, 2),
            "input_chars": input_chars,
            "output_chars": output_chars,
            "tool_calls": tool_calls or []
        })
    
    def add_tool_call(self, tool_name: str, args: Dict, result: str, duration_ms: float):
        self.tool_calls.append({
            "tool_name": tool_name,
            "tool_args": args,
            "result_preview": result[:200] if result else "",
            "duration_ms": round(duration_ms, 2),
            "timestamp": datetime.now().isoformat()
        })
    
    def add_node_execution(self, node_name: str, duration_ms: float):
        self.node_executions.append({
            "node_name": node_name,
            "duration_ms": round(duration_ms, 2),
            "timestamp": datetime.now().isoformat()
        })
    
    def add_edge(self, from_node: str, to_node: str):
        self.edges_traversed.append(f"{from_node} -> {to_node}")
    
    def compute_metrics(self) -> Dict:
        """Compute aggregate metrics."""
        total_input_chars = sum(call.get("input_chars", 0) for call in self.llm_calls)
        total_output_chars = sum(call.get("output_chars", 0) for call in self.llm_calls)
        llm_durations = [call.get("duration_ms", 0) for call in self.llm_calls]
        tool_durations = [call.get("duration_ms", 0) for call in self.tool_calls]
        
        return {
            "input_tokens": total_input_chars // 4,
            "output_tokens": total_output_chars // 4,
            "reasoning_tokens": 0,
            "total_tokens": (total_input_chars + total_output_chars) // 4,
            "agent_transfers": len(self.llm_calls),
            "tool_transfers": len(self.tool_calls),
            "message_transfers": len(self.llm_calls) + len(self.tool_calls),
            "total_llm_calls": len(self.llm_calls),
            "total_tool_calls": len(self.tool_calls),
            "total_steps": len(self.llm_calls) + len(self.tool_calls),
            "avg_llm_latency_ms": sum(llm_durations) / len(llm_durations) if llm_durations else 0,
            "avg_tool_latency_ms": sum(tool_durations) / len(tool_durations) if tool_durations else 0,
            "total_llm_time_ms": sum(llm_durations),
            "total_tool_time_ms": sum(tool_durations),
            "input_chars": total_input_chars,
            "output_chars": total_output_chars,
            "tool_names_used": list(set(call.get("tool_name", "") for call in self.tool_calls))
        }
    
    def to_dict(self) -> Dict:
        """Convert to dictionary matching friend's format."""
        metrics = self.compute_metrics()
        
        agent_transfers = [
            {"from_node": "start", "to_node": "llm", "transition_type": "entry_point",
             "timestamp": datetime.fromtimestamp(self.start_time).isoformat()}
        ]
        if self.end_time:
            agent_transfers.append(
                {"from_node": "llm", "to_node": "end", "transition_type": "completion",
                 "timestamp": datetime.fromtimestamp(self.end_time).isoformat()}
            )
        
        message_transfers = [
            {"message_type": "input", "role": "user", "content_preview": self.question[:200],
             "estimated_tokens": metrics["input_tokens"],
             "timestamp": datetime.fromtimestamp(self.start_time).isoformat()}
        ]
        if self.final_output:
            message_transfers.append(
                {"message_type": "output", "role": "assistant", "content_preview": self.final_output[:200],
                 "estimated_tokens": metrics["output_tokens"],
                 "timestamp": datetime.fromtimestamp(self.end_time).isoformat() if self.end_time else None}
            )
        
        return {
            "thread_id": "1",
            "timestamp": datetime.fromtimestamp(self.start_time).isoformat(),
            "trace_enabled": True,
            "agent_type": "StateGraph",
            "total_duration_ms": round(self.total_duration_ms, 2) if self.total_duration_ms else 0,
            
            "agent_transfers": agent_transfers,
            "tool_transfers": self.tool_calls,
            "message_transfers": message_transfers,
            
            "token_usage": {
                "input_tokens": metrics["input_tokens"],
                "output_tokens": metrics["output_tokens"],
                "reasoning_tokens": 0,
                "total_tokens": metrics["total_tokens"]
            },
            
            "nodes_executed": [
                {"node_name": "llm", "execution_count": len(self.llm_calls),
                 "duration_ms": metrics["total_llm_time_ms"],
                 "timestamp": datetime.fromtimestamp(self.end_time).isoformat() if self.end_time else None},
                {"node_name": "tools", "execution_count": len(self.tool_calls),
                 "duration_ms": metrics["total_tool_time_ms"],
                 "timestamp": datetime.fromtimestamp(self.end_time).isoformat() if self.end_time else None}
            ],
            
            "edges_traversed": self.edges_traversed,
            
            "config": {"trace": True, "recursion_limit": 25},
            "question": self.question,
            "question_id": 1,
            "metrics": metrics
        }
    
    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)
    
    def to_csv_row(self) -> Dict:
        """Return flat dictionary for CSV export."""
        metrics = self.compute_metrics()
        return {
            "agent_type": "StateGraph",
            "trace_id": self.trace_id,
            "question": self.question,
            "start_time": datetime.fromtimestamp(self.start_time).isoformat(),
            "end_time": datetime.fromtimestamp(self.end_time).isoformat() if self.end_time else None,
            "total_duration_ms": round(self.total_duration_ms, 2) if self.total_duration_ms else None,
            "input_tokens": metrics["input_tokens"],
            "output_tokens": metrics["output_tokens"],
            "reasoning_tokens": 0,
            "total_tokens": metrics["total_tokens"],
            "agent_transfers": metrics["agent_transfers"],
            "tool_transfers": metrics["tool_transfers"],
            "message_transfers": metrics["message_transfers"],
            "total_llm_calls": metrics["total_llm_calls"],
            "total_tool_calls": metrics["total_tool_calls"],
            "total_steps": metrics["total_steps"],
            "avg_llm_latency_ms": round(metrics["avg_llm_latency_ms"], 2),
            "avg_tool_latency_ms": round(metrics["avg_tool_latency_ms"], 2),
            "total_llm_time_ms": round(metrics["total_llm_time_ms"], 2),
            "total_tool_time_ms": round(metrics["total_tool_time_ms"], 2),
            "input_chars": metrics["input_chars"],
            "output_chars": metrics["output_chars"],
            "tools_used": ", ".join(metrics["tool_names_used"])
        }


# ============================================================================
# STATE
# ============================================================================

class AgentState(TypedDict):
    messages: Annotated[list, operator.add]


# ============================================================================
# TRACED STATEGRAPH AGENT
# ============================================================================

class TracedStateGraphAgent:
    """StateGraph agent with full execution tracing."""
    
    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.llm = ChatOllama(model=OLLAMA_MODEL, temperature=0.7).bind_tools(TOOLS)
        self.trace: Optional[StateGraphTrace] = None
    
    def _llm_node(self, state: AgentState) -> dict:
        """LLM node with tracing."""
        start = time.time()
        messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
        input_chars = sum(len(str(m.content)) for m in messages)
        
        response = self.llm.invoke(messages)
        
        duration = (time.time() - start) * 1000
        output_chars = len(str(response.content)) if response.content else 0
        
        tool_calls = []
        if hasattr(response, "tool_calls") and response.tool_calls:
            tool_calls = [{"name": tc["name"], "args": tc["args"]} for tc in response.tool_calls]
        
        self.trace.add_llm_call(duration, input_chars, output_chars, tool_calls)
        self.trace.add_node_execution("llm", duration)
        
        if self.verbose:
            print(f"[TRACE] LLM call: {duration:.1f}ms, tools: {[tc['name'] for tc in tool_calls]}")
        
        return {"messages": [response]}
    
    def _tool_node(self, state: AgentState) -> dict:
        """Tool node with tracing."""
        last_message = state["messages"][-1]
        results = []
        
        for tool_call in last_message.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            
            start = time.time()
            tool_fn = TOOL_MAP.get(tool_name)
            result = tool_fn.invoke(tool_args) if tool_fn else f"Unknown tool: {tool_name}"
            duration = (time.time() - start) * 1000
            
            self.trace.add_tool_call(tool_name, tool_args, result, duration)
            self.trace.add_edge("llm", tool_name)
            self.trace.add_edge(tool_name, "llm")
            
            if self.verbose:
                print(f"[TRACE] Tool {tool_name}: {duration:.1f}ms")
            
            results.append(ToolMessage(content=result, tool_call_id=tool_call["id"]))
        
        self.trace.add_node_execution("tools", sum(tc["duration_ms"] for tc in self.trace.tool_calls[-len(results):]))
        return {"messages": results}
    
    def _should_use_tools(self, state: AgentState) -> str:
        """Routing function with edge tracking."""
        last_message = state["messages"][-1]
        if hasattr(last_message, "tool_calls") and last_message.tool_calls:
            return "tools"
        return "end"
    
    def _build_graph(self):
        """Build the StateGraph."""
        graph = StateGraph(AgentState)
        graph.add_node("llm", self._llm_node)
        graph.add_node("tools", self._tool_node)
        graph.set_entry_point("llm")
        graph.add_conditional_edges("llm", self._should_use_tools, {"tools": "tools", "end": END})
        graph.add_edge("tools", "llm")
        return graph.compile()
    
    def execute_with_trace(self, question: str) -> tuple[str, StateGraphTrace]:
        """Execute question with full tracing."""
        self.trace = StateGraphTrace(
            trace_id=str(uuid.uuid4()),
            question=question,
            start_time=time.time()
        )
        self.trace.add_edge("start", "llm")
        
        try:
            agent = self._build_graph()
            result = agent.invoke({"messages": [HumanMessage(content=question)]})
            
            # Extract final response
            messages = result.get("messages", [])
            for msg in reversed(messages):
                if isinstance(msg, AIMessage) and msg.content:
                    self.trace.final_output = msg.content
                    break
            
            self.trace.add_edge("llm", "end")
            
        except Exception as e:
            self.trace.error = str(e)
        
        self.trace.end_time = time.time()
        self.trace.total_duration_ms = (self.trace.end_time - self.trace.start_time) * 1000
        
        return self.trace.final_output, self.trace


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    agent = TracedStateGraphAgent(verbose=True)
    
    question = "How many rock albums are in the database?"
    print(f"\nQuestion: {question}\n")
    
    response, trace = agent.execute_with_trace(question)
    
    # Save JSON
    with open("stategraph_trace.json", "w") as f:
        f.write(trace.to_json())
    
    # Save CSV
    csv_row = trace.to_csv_row()
    with open("stategraph_trace.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=csv_row.keys())
        writer.writeheader()
        writer.writerow(csv_row)
    
    print(f"\nSaved: stategraph_trace.json, stategraph_trace.csv")
    print(f"\nMetrics:")
    metrics = trace.compute_metrics()
    print(f"  input_tokens: {metrics['input_tokens']}")
    print(f"  output_tokens: {metrics['output_tokens']}")
    print(f"  agent_transfers: {metrics['agent_transfers']}")
    print(f"  tool_transfers: {metrics['tool_transfers']}")
    print(f"  edges: {trace.edges_traversed}")
