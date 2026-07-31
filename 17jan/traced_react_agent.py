"""
Traced ReactAgent Implementation with Full Execution Tracing

Provides comprehensive end-to-end tracing for LangGraph ReAct agent executions,
capturing reasoning steps, tool invocations, state transitions, and metrics
in a structured JSON format.
"""

import json
import time
import uuid
import sqlite3
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Literal, Optional, Union
from datetime import datetime

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
from langchain_core.outputs import LLMResult
from langchain_core.agents import AgentAction, AgentFinish
from langgraph.prebuilt import create_react_agent
from langchain_ollama import ChatOllama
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
# TRACE DATA MODELS
# ============================================================================

@dataclass
class TraceStep:
    """Individual step in the execution trace."""
    step_id: str
    step_type: Literal["llm_call", "tool_call", "agent_action", "agent_finish", "state_transition"]
    timestamp: float
    duration_ms: Optional[float] = None
    input_data: Dict[str, Any] = field(default_factory=dict)
    output_data: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            "step_id": self.step_id,
            "step_type": self.step_type,
            "timestamp": self.timestamp,
            "timestamp_iso": datetime.fromtimestamp(self.timestamp).isoformat(),
            "duration_ms": self.duration_ms,
            "input_data": self.input_data,
            "output_data": self.output_data,
            "metadata": self.metadata
        }


@dataclass
class ExecutionTrace:
    """Complete execution trace for a single question."""
    trace_id: str
    question: str
    start_time: float
    end_time: Optional[float] = None
    total_duration_ms: Optional[float] = None
    steps: List[TraceStep] = field(default_factory=list)
    state_snapshots: List[Dict] = field(default_factory=list)
    final_output: str = ""
    error: Optional[str] = None
    metrics: Dict[str, Any] = field(default_factory=dict)
    
    def compute_metrics(self):
        """Compute aggregate metrics from steps including all transfer metrics."""
        llm_calls = [s for s in self.steps if s.step_type == "llm_call"]
        tool_calls = [s for s in self.steps if s.step_type == "tool_call"]
        agent_actions = [s for s in self.steps if s.step_type == "agent_action"]
        
        # Token counts
        total_input_tokens = sum(
            s.metadata.get("input_tokens", 0) for s in llm_calls
        )
        total_output_tokens = sum(
            s.metadata.get("output_tokens", 0) for s in llm_calls
        )
        # Reasoning tokens = output tokens that led to tool calls (intermediate reasoning)
        reasoning_tokens = sum(
            s.metadata.get("output_tokens", 0) for s in llm_calls 
            if s.output_data.get("tool_calls")
        )
        
        # Latencies
        llm_durations = [s.duration_ms for s in llm_calls if s.duration_ms]
        tool_durations = [s.duration_ms for s in tool_calls if s.duration_ms]
        
        # Transfer metrics
        # Agent transfer = number of times control passed to agent (LLM calls)
        agent_transfers = len(llm_calls)
        # Tool transfer = number of tool invocations
        tool_transfers = len(tool_calls)
        # Message transfer = total messages exchanged (from state snapshots)
        max_message_count = max((s.get("message_count", 0) for s in self.state_snapshots), default=0)
        
        # Input/output character counts (for when tokens aren't available)
        total_input_chars = sum(
            s.input_data.get("prompt_length", 0) for s in llm_calls
        )
        total_output_chars = sum(
            s.output_data.get("content_length", 0) for s in llm_calls
        )
        
        self.metrics = {
            # Token metrics
            "input_tokens": total_input_tokens,
            "output_tokens": total_output_tokens,
            "reasoning_tokens": reasoning_tokens,
            "total_tokens": total_input_tokens + total_output_tokens,
            
            # Transfer metrics  
            "agent_transfers": agent_transfers,
            "tool_transfers": tool_transfers,
            "message_transfers": max_message_count,
            
            # Call counts
            "total_llm_calls": len(llm_calls),
            "total_tool_calls": len(tool_calls),
            "total_steps": len(self.steps),
            
            # Latencies
            "avg_llm_latency_ms": sum(llm_durations) / len(llm_durations) if llm_durations else 0,
            "avg_tool_latency_ms": sum(tool_durations) / len(tool_durations) if tool_durations else 0,
            "total_llm_time_ms": sum(llm_durations),
            "total_tool_time_ms": sum(tool_durations),
            
            # Character counts (fallback when tokens not available)
            "input_chars": total_input_chars,
            "output_chars": total_output_chars,
            
            # Tool details
            "tool_names_used": list(set(s.metadata.get("tool_name", "") for s in tool_calls))
        }
    
    def to_dict(self) -> Dict:
        """Convert trace to dictionary matching the required format."""
        self.compute_metrics()
        
        # Build agent_transfers from state snapshots
        agent_transfers = []
        if self.state_snapshots:
            agent_transfers.append({
                "from_node": "start",
                "to_node": "agent",
                "transition_type": "entry_point",
                "timestamp": datetime.fromtimestamp(self.start_time).isoformat()
            })
        if self.end_time:
            agent_transfers.append({
                "from_node": "agent",
                "to_node": "end",
                "transition_type": "completion",
                "timestamp": datetime.fromtimestamp(self.end_time).isoformat()
            })
        
        # Build tool_transfers from tool call steps
        tool_transfers = []
        for step in self.steps:
            if step.step_type == "tool_call":
                tool_transfers.append({
                    "tool_name": step.metadata.get("tool_name", "unknown"),
                    "tool_args": step.input_data.get("args", {}),
                    "result_preview": step.output_data.get("result_preview", "")[:200],
                    "duration_ms": round(step.duration_ms, 2) if step.duration_ms else 0,
                    "timestamp": datetime.fromtimestamp(step.timestamp).isoformat()
                })
        
        # Build message_transfers
        message_transfers = []
        # Input message
        input_chars = self.metrics.get("input_chars", 0)
        message_transfers.append({
            "message_type": "input",
            "role": "user",
            "content_preview": self.question[:200],
            "estimated_tokens": input_chars // 4,  # Rough estimate: 4 chars per token
            "timestamp": datetime.fromtimestamp(self.start_time).isoformat()
        })
        # Output message
        output_chars = self.metrics.get("output_chars", 0)
        if self.final_output:
            message_transfers.append({
                "message_type": "output",
                "role": "assistant",
                "content_preview": self.final_output[:200],
                "estimated_tokens": output_chars // 4,
                "timestamp": datetime.fromtimestamp(self.end_time).isoformat() if self.end_time else None
            })
        
        # Build nodes_executed
        nodes_executed = [{
            "node_name": "react_agent",
            "execution_count": self.metrics.get("total_llm_calls", 0),
            "duration_ms": round(self.total_duration_ms, 2) if self.total_duration_ms else 0,
            "timestamp": datetime.fromtimestamp(self.end_time).isoformat() if self.end_time else None
        }]
        
        # Build edges_traversed
        edges_traversed = ["start -> agent"]
        for step in self.steps:
            if step.step_type == "tool_call":
                tool_name = step.metadata.get("tool_name", "tool")
                edges_traversed.append(f"agent -> {tool_name}")
                edges_traversed.append(f"{tool_name} -> agent")
        edges_traversed.append("agent -> end")
        
        return {
            "thread_id": "1",
            "timestamp": datetime.fromtimestamp(self.start_time).isoformat(),
            "trace_enabled": True,
            "agent_type": "ReAct",
            "total_duration_ms": round(self.total_duration_ms, 2) if self.total_duration_ms else 0,
            
            "agent_transfers": agent_transfers,
            "tool_transfers": tool_transfers,
            "message_transfers": message_transfers,
            
            "token_usage": {
                "input_tokens": self.metrics.get("input_tokens", 0) or (input_chars // 4),
                "output_tokens": self.metrics.get("output_tokens", 0) or (output_chars // 4),
                "reasoning_tokens": self.metrics.get("reasoning_tokens", 0),
                "total_tokens": self.metrics.get("total_tokens", 0) or ((input_chars + output_chars) // 4)
            },
            
            "nodes_executed": nodes_executed,
            "edges_traversed": edges_traversed,
            
            "config": {
                "trace": True,
                "recursion_limit": 25
            },
            
            "question": self.question,
            "question_id": 1,
            "final_output": self.final_output,
            "error": self.error,
            
            # Keep detailed steps for debugging
            "steps": [s.to_dict() for s in self.steps],
            "metrics": self.metrics
        }
    
    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)
    
    def to_csv_row(self) -> Dict:
        """Return a flat dictionary suitable for CSV export."""
        self.compute_metrics()
        
        # Use character-based estimation if actual tokens are 0
        input_chars = self.metrics.get("input_chars", 0)
        output_chars = self.metrics.get("output_chars", 0)
        input_tokens = self.metrics.get("input_tokens", 0) or (input_chars // 4)
        output_tokens = self.metrics.get("output_tokens", 0) or (output_chars // 4)
        
        return {
            "agent_type": "ReactAgent",
            "trace_id": self.trace_id,
            "question": self.question,
            "start_time": datetime.fromtimestamp(self.start_time).isoformat(),
            "end_time": datetime.fromtimestamp(self.end_time).isoformat() if self.end_time else None,
            "total_duration_ms": round(self.total_duration_ms, 2) if self.total_duration_ms else None,
            
            # Token metrics (with fallback estimation)
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "reasoning_tokens": self.metrics.get("reasoning_tokens", 0),
            "total_tokens": input_tokens + output_tokens,
            
            # Transfer metrics
            "agent_transfers": self.metrics.get("agent_transfers", 0),
            "tool_transfers": self.metrics.get("tool_transfers", 0),
            "message_transfers": self.metrics.get("message_transfers", 0),
            
            # Call counts
            "total_llm_calls": self.metrics.get("total_llm_calls", 0),
            "total_tool_calls": self.metrics.get("total_tool_calls", 0),
            "total_steps": self.metrics.get("total_steps", 0),
            
            # Latencies
            "avg_llm_latency_ms": round(self.metrics.get("avg_llm_latency_ms", 0), 2),
            "avg_tool_latency_ms": round(self.metrics.get("avg_tool_latency_ms", 0), 2),
            "total_llm_time_ms": round(self.metrics.get("total_llm_time_ms", 0), 2),
            "total_tool_time_ms": round(self.metrics.get("total_tool_time_ms", 0), 2),
            
            # Character counts (fallback)
            "input_chars": self.metrics.get("input_chars", 0),
            "output_chars": self.metrics.get("output_chars", 0),
            
            # Tools used
            "tools_used": ", ".join(self.metrics.get("tool_names_used", []))
        }


# ============================================================================
# EXECUTION TRACER CALLBACK HANDLER
# ============================================================================

class ExecutionTracer(BaseCallbackHandler):
    """
    Custom callback handler that captures comprehensive execution traces
    from LangGraph/LangChain agent executions.
    """
    
    def __init__(self, trace: ExecutionTrace, verbose: bool = False):
        super().__init__()
        self.trace = trace
        self.verbose = verbose
        self._step_counter = 0
        self._pending_steps: Dict[str, TraceStep] = {}  # run_id -> TraceStep
        
    def _next_step_id(self) -> str:
        self._step_counter += 1
        return f"step-{self._step_counter:03d}"
    
    def _log(self, message: str):
        if self.verbose:
            print(f"[TRACE] {message}")
    
    # -------------------------------------------------------------------------
    # LLM Callbacks
    # -------------------------------------------------------------------------
    
    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        *,
        run_id: uuid.UUID,
        **kwargs: Any
    ) -> None:
        """Called when LLM starts processing."""
        step = TraceStep(
            step_id=self._next_step_id(),
            step_type="llm_call",
            timestamp=time.time(),
            input_data={
                "prompts": prompts if len(prompts) <= 3 else [f"{len(prompts)} prompts"],
                "prompt_length": sum(len(p) for p in prompts)
            },
            metadata={
                "model": serialized.get("kwargs", {}).get("model", OLLAMA_MODEL),
                "run_id": str(run_id)
            }
        )
        self._pending_steps[str(run_id)] = step
        self._log(f"LLM Start: {step.step_id}")
    
    def on_llm_end(
        self,
        response: LLMResult,
        *,
        run_id: uuid.UUID,
        **kwargs: Any
    ) -> None:
        """Called when LLM finishes processing."""
        run_id_str = str(run_id)
        if run_id_str in self._pending_steps:
            step = self._pending_steps.pop(run_id_str)
            step.duration_ms = (time.time() - step.timestamp) * 1000
            
            # Extract generation info
            if response.generations:
                gen = response.generations[0][0] if response.generations[0] else None
                if gen:
                    content = gen.text if hasattr(gen, 'text') else str(gen.message.content if hasattr(gen, 'message') else "")
                    step.output_data = {
                        "content_preview": content[:500] + "..." if len(content) > 500 else content,
                        "content_length": len(content)
                    }
                    
                    # Check for tool calls
                    if hasattr(gen, 'message') and hasattr(gen.message, 'tool_calls'):
                        tool_calls = gen.message.tool_calls
                        if tool_calls:
                            step.output_data["tool_calls"] = [
                                {"name": tc.get("name"), "args": tc.get("args")}
                                for tc in tool_calls
                            ]
            
            # Token usage
            if response.llm_output:
                token_usage = response.llm_output.get("token_usage", {})
                step.metadata["input_tokens"] = token_usage.get("prompt_tokens", 0)
                step.metadata["output_tokens"] = token_usage.get("completion_tokens", 0)
            
            self.trace.steps.append(step)
            self._log(f"LLM End: {step.step_id} ({step.duration_ms:.1f}ms)")
    
    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: uuid.UUID,
        **kwargs: Any
    ) -> None:
        """Called when LLM errors."""
        run_id_str = str(run_id)
        if run_id_str in self._pending_steps:
            step = self._pending_steps.pop(run_id_str)
            step.duration_ms = (time.time() - step.timestamp) * 1000
            step.output_data = {"error": str(error)}
            step.metadata["error"] = True
            self.trace.steps.append(step)
            self._log(f"LLM Error: {step.step_id} - {error}")
    
    # -------------------------------------------------------------------------
    # Tool Callbacks
    # -------------------------------------------------------------------------
    
    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        *,
        run_id: uuid.UUID,
        **kwargs: Any
    ) -> None:
        """Called when a tool starts."""
        tool_name = serialized.get("name", "unknown")
        
        # Parse input
        try:
            input_data = json.loads(input_str) if isinstance(input_str, str) and input_str.startswith("{") else {"input": input_str}
        except:
            input_data = {"input": str(input_str)}
        
        step = TraceStep(
            step_id=self._next_step_id(),
            step_type="tool_call",
            timestamp=time.time(),
            input_data={"tool_name": tool_name, "args": input_data},
            metadata={"tool_name": tool_name, "run_id": str(run_id)}
        )
        self._pending_steps[str(run_id)] = step
        self._log(f"Tool Start: {tool_name} ({step.step_id})")
    
    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: uuid.UUID,
        **kwargs: Any
    ) -> None:
        """Called when a tool finishes."""
        run_id_str = str(run_id)
        if run_id_str in self._pending_steps:
            step = self._pending_steps.pop(run_id_str)
            step.duration_ms = (time.time() - step.timestamp) * 1000
            
            # Handle different output types (str, ToolMessage, etc.)
            if hasattr(output, 'content'):
                output_str = str(output.content)
            else:
                output_str = str(output)
            
            step.output_data = {
                "result_preview": output_str[:500] + "..." if len(output_str) > 500 else output_str,
                "result_length": len(output_str)
            }
            self.trace.steps.append(step)
            self._log(f"Tool End: {step.metadata['tool_name']} ({step.duration_ms:.1f}ms)")
    
    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: uuid.UUID,
        **kwargs: Any
    ) -> None:
        """Called when a tool errors."""
        run_id_str = str(run_id)
        if run_id_str in self._pending_steps:
            step = self._pending_steps.pop(run_id_str)
            step.duration_ms = (time.time() - step.timestamp) * 1000
            step.output_data = {"error": str(error)}
            step.metadata["error"] = True
            self.trace.steps.append(step)
            self._log(f"Tool Error: {step.metadata['tool_name']} - {error}")
    
    # -------------------------------------------------------------------------
    # Agent Callbacks
    # -------------------------------------------------------------------------
    
    def on_agent_action(
        self,
        action: AgentAction,
        *,
        run_id: uuid.UUID,
        **kwargs: Any
    ) -> None:
        """Called when agent takes an action (reasoning step)."""
        step = TraceStep(
            step_id=self._next_step_id(),
            step_type="agent_action",
            timestamp=time.time(),
            input_data={
                "tool": action.tool,
                "tool_input": action.tool_input,
                "log_preview": action.log[:300] + "..." if len(action.log) > 300 else action.log
            },
            metadata={"reasoning": action.log}
        )
        self.trace.steps.append(step)
        self._log(f"Agent Action: {action.tool}")
    
    def on_agent_finish(
        self,
        finish: AgentFinish,
        *,
        run_id: uuid.UUID,
        **kwargs: Any
    ) -> None:
        """Called when agent finishes (final answer)."""
        step = TraceStep(
            step_id=self._next_step_id(),
            step_type="agent_finish",
            timestamp=time.time(),
            output_data={
                "output": finish.return_values,
                "log_preview": finish.log[:500] + "..." if len(finish.log) > 500 else finish.log
            }
        )
        self.trace.steps.append(step)
        self._log(f"Agent Finish")
    
    # -------------------------------------------------------------------------
    # Chain/Graph Callbacks (for state transitions)
    # -------------------------------------------------------------------------
    
    def on_chain_start(
        self,
        serialized: Optional[Dict[str, Any]],
        inputs: Dict[str, Any],
        *,
        run_id: uuid.UUID,
        **kwargs: Any
    ) -> None:
        """Called when a chain/graph node starts."""
        # Handle None serialized (can happen with LangGraph nodes)
        if serialized is None:
            chain_name = "unknown"
        else:
            chain_name = serialized.get("name", serialized.get("id", ["unknown"])[-1] if serialized.get("id") else "unknown")
        
        # Capture state snapshot
        if isinstance(inputs, dict) and "messages" in inputs:
            messages_summary = []
            for msg in inputs["messages"][-5:]:  # Last 5 messages
                if hasattr(msg, 'content'):
                    content_str = str(msg.content) if msg.content else ""
                    content = content_str[:100] + "..." if len(content_str) > 100 else content_str
                    msg_type = type(msg).__name__
                    messages_summary.append({"type": msg_type, "content_preview": content})
            
            self.trace.state_snapshots.append({
                "timestamp": time.time(),
                "chain": chain_name,
                "message_count": len(inputs["messages"]),
                "recent_messages": messages_summary
            })
        
        self._log(f"Chain Start: {chain_name}")
    
    def on_chain_end(
        self,
        outputs: Dict[str, Any],
        *,
        run_id: uuid.UUID,
        **kwargs: Any
    ) -> None:
        """Called when a chain/graph node ends."""
        self._log(f"Chain End")


# ============================================================================
# TOOLS (same as original)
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
    """Get schema information for specified tables. Use this AFTER list_tables to understand table structure.
    
    Args:
        table_names: Comma-separated list of table names (e.g., "Album, Genre, Track")
    """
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
            pk_cols = []
            for col in columns:
                col_name, col_type, not_null, default, is_pk = col[1], col[2], col[3], col[4], col[5]
                col_def = f'\t"{col_name}" {col_type or "TEXT"}'
                if not_null:
                    col_def += " NOT NULL"
                col_defs.append(col_def)
                if is_pk:
                    pk_cols.append(col_name)
            
            result += ",\n".join(col_defs)
            if pk_cols:
                result += f',\n\tPRIMARY KEY ("{", ".join(pk_cols)}")'
            
            cursor.execute(f"PRAGMA foreign_key_list({table});")
            fks = cursor.fetchall()
            for fk in fks:
                result += f',\n\tFOREIGN KEY("{fk[3]}") REFERENCES "{fk[2]}" ("{fk[4]}")'
            
            result += "\n)\n"
            
            cursor.execute(f"SELECT * FROM {table} LIMIT 3;")
            rows = cursor.fetchall()
            col_names = [col[1] for col in columns]
            
            result += f"\n/*\n3 rows from {table} table:\n"
            result += "\t".join(col_names) + "\n"
            for row in rows:
                result += "\t".join(str(v)[:30] if v is not None else "None" for v in row) + "\n"
            result += "*/\n"
        
        conn.close()
        return result
    except Exception as e:
        return f"Error getting schema: {e}"


@tool
def execute_sql(query: str) -> str:
    """Execute SQL query on the Chinook database. Use this AFTER understanding the schema.
    
    Args:
        query: The SQL query to execute
    """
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


# ============================================================================
# TRACED REACT AGENT
# ============================================================================

class TracedReactAgent:
    """
    Wrapper around LangGraph's create_react_agent that provides
    comprehensive execution tracing.
    """
    
    def __init__(self, model: str = OLLAMA_MODEL, verbose: bool = True):
        self.model = model
        self.verbose = verbose
        self.llm = ChatOllama(model=model, temperature=0.7)
        self.agent = create_react_agent(
            model=self.llm,
            tools=TOOLS,
            prompt=SYSTEM_PROMPT
        )
    
    def execute_with_trace(self, question: str) -> tuple[str, ExecutionTrace]:
        """
        Execute a question and return both the response and complete trace.
        
        Args:
            question: The question to ask the agent
            
        Returns:
            Tuple of (response_text, ExecutionTrace)
        """
        # Create trace
        trace = ExecutionTrace(
            trace_id=str(uuid.uuid4()),
            question=question,
            start_time=time.time()
        )
        
        # Create tracer callback
        tracer = ExecutionTracer(trace, verbose=self.verbose)
        
        try:
            # Execute with tracing callbacks
            result = self.agent.invoke(
                {"messages": [HumanMessage(content=question)]},
                config={"callbacks": [tracer]}
            )
            
            # Extract final response
            messages = result.get("messages", [])
            final_response = ""
            for msg in reversed(messages):
                if isinstance(msg, AIMessage) and msg.content:
                    final_response = msg.content
                    break
            
            trace.final_output = final_response
            
        except Exception as e:
            trace.error = str(e)
            final_response = f"Error: {e}"
        
        # Finalize trace
        trace.end_time = time.time()
        trace.total_duration_ms = (trace.end_time - trace.start_time) * 1000
        trace.compute_metrics()
        
        return final_response, trace
    
    def execute_and_save_trace(
        self, 
        question: str, 
        output_file: str = "execution_trace.json"
    ) -> str:
        """
        Execute a question and save the trace to a JSON file.
        
        Args:
            question: The question to ask
            output_file: Path to save the JSON trace
            
        Returns:
            The agent's response
        """
        response, trace = self.execute_with_trace(question)
        
        with open(output_file, 'w') as f:
            f.write(trace.to_json())
        
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"Trace saved to: {output_file}")
            print(f"{'='*60}")
        
        return response


def print_trace_summary(trace: ExecutionTrace):
    """Print a human-readable summary of the execution trace."""
    print("\n" + "=" * 70)
    print("EXECUTION TRACE SUMMARY")
    print("=" * 70)
    print(f"Trace ID: {trace.trace_id}")
    print(f"Question: {trace.question}")
    print(f"Duration: {trace.total_duration_ms:.1f}ms")
    print(f"Error: {trace.error or 'None'}")
    print("-" * 70)
    
    print("\nSTEPS:")
    for step in trace.steps:
        duration = f"({step.duration_ms:.1f}ms)" if step.duration_ms else ""
        print(f"  [{step.step_id}] {step.step_type} {duration}")
        
        if step.step_type == "tool_call":
            tool_name = step.input_data.get("tool_name", "unknown")
            print(f"         Tool: {tool_name}")
            if "result_preview" in step.output_data:
                preview = step.output_data["result_preview"][:100]
                print(f"         Result: {preview}...")
        
        elif step.step_type == "llm_call":
            if "tool_calls" in step.output_data:
                tools = [tc["name"] for tc in step.output_data["tool_calls"]]
                print(f"         Called tools: {', '.join(tools)}")
    
    print("-" * 70)
    print("\nMETRICS:")
    for key, value in trace.metrics.items():
        print(f"  {key}: {value}")
    
    print("-" * 70)
    print("\nFINAL OUTPUT:")
    print(f"  {trace.final_output[:500]}...")
    print("=" * 70 + "\n")


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    # Example usage
    agent = TracedReactAgent(verbose=True)
    
    question = "How many albums are in the database?"
    
    print("\n" + "=" * 60)
    print("TRACED REACT AGENT - Example Execution")
    print("=" * 60)
    print(f"\nQuestion: {question}\n")
    
    response, trace = agent.execute_with_trace(question)
    
    # Print summary
    print_trace_summary(trace)
    
    # Save to file
    with open("execution_trace.json", "w") as f:
        f.write(trace.to_json())
    
    print(f"Full trace saved to: execution_trace.json")
