"""
A2A (Agent-to-Agent) Multi-Agent System for Chinook Database

Architecture:
  3 independent agents, each with its own LLM instance and reasoning loop,
  communicating via structured state (explicit message passing).

  Flow: User → Planner Agent → SQL Agent → Response Agent → Final Output

  - Planner Agent: Understands the query, creates a structured plan
  - SQL Agent: Executes schema discovery + SQL generation + SQL execution (has tools)
  - Response Agent: Formats raw results into a user-friendly answer
"""

import sqlite3
import time
import json
import uuid
import operator
from typing import Annotated, TypedDict, Optional, Dict, List, Any
from datetime import datetime
from dataclasses import dataclass, field

from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

# ============================================================================
# CONFIG
# ============================================================================

DATABASE_PATH = "Chinook.db"
OLLAMA_MODEL = "qwen2.5:7b"
SQL_AGENT_MAX_ITERATIONS = 10  # Max tool-calling loop iterations for SQL Agent

# ============================================================================
# TOOLS (only used by SQL Agent)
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

            result += f'\n\nCREATE TABLE "{table}" (\n'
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
                pk_joined = '", "'.join(pk_cols)
                result += f',\n\tPRIMARY KEY ("{pk_joined}")'

            cursor.execute(f"PRAGMA foreign_key_list({table});")
            fks = cursor.fetchall()
            for fk in fks:
                fk_from = fk[3]
                fk_table = fk[2]
                fk_to = fk[4]
                result += f',\n\tFOREIGN KEY("{fk_from}") REFERENCES "{fk_table}" ("{fk_to}")'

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


SQL_TOOLS = [list_tables, get_schema, execute_sql]
SQL_TOOL_MAP = {
    "list_tables": list_tables,
    "get_schema": get_schema,
    "execute_sql": execute_sql,
}


# ============================================================================
# A2A PROTOCOL: Agent Cards (Google A2A Standard)
# ============================================================================

@dataclass
class AgentSkill:
    """A skill that an agent can perform."""
    id: str
    name: str
    description: str
    tags: List[str] = field(default_factory=list)
    examples: List[str] = field(default_factory=list)


@dataclass
class AgentCapabilities:
    """Capabilities of an agent."""
    streaming: bool = False
    pushNotifications: bool = False
    stateTransitionHistory: bool = True


@dataclass
class AgentAuthentication:
    """Authentication requirements for an agent."""
    schemes: List[str] = field(default_factory=lambda: ["apiKey"])


@dataclass
class AgentCard:
    """A2A Protocol Agent Card — metadata describing an agent's identity and capabilities."""
    name: str
    description: str
    url: str
    version: str
    defaultInputModes: List[str] = field(default_factory=lambda: ["text"])
    defaultOutputModes: List[str] = field(default_factory=lambda: ["text"])
    capabilities: AgentCapabilities = field(default_factory=AgentCapabilities)
    skills: List[AgentSkill] = field(default_factory=list)
    authentication: AgentAuthentication = field(default_factory=AgentAuthentication)

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "description": self.description,
            "url": self.url,
            "version": self.version,
            "defaultInputModes": self.defaultInputModes,
            "defaultOutputModes": self.defaultOutputModes,
            "capabilities": {
                "streaming": self.capabilities.streaming,
                "pushNotifications": self.capabilities.pushNotifications,
                "stateTransitionHistory": self.capabilities.stateTransitionHistory,
            },
            "skills": [
                {
                    "id": s.id,
                    "name": s.name,
                    "description": s.description,
                    "tags": s.tags,
                    "examples": s.examples,
                }
                for s in self.skills
            ],
            "authentication": {"schemes": self.authentication.schemes},
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


# ── Skills ──────────────────────────────────────────────────────────────────

planner_skill = AgentSkill(
    id="query_planning",
    name="Query Planning",
    description="Analyzes natural-language questions about a music database and produces a structured execution plan.",
    tags=["planning", "nlp", "decomposition"],
    examples=[
        "How many tracks are in the database?",
        "Which artist has the most albums?",
    ],
)

sql_skill = AgentSkill(
    id="sql_execution",
    name="SQL Execution",
    description="Discovers database schema and executes SQL queries using list_tables, get_schema, and execute_sql tools.",
    tags=["sql", "database", "tools", "chinook"],
    examples=[
        "SELECT COUNT(*) FROM Track;",
        "List tables, get schema for Album, run a JOIN query.",
    ],
)

response_skill = AgentSkill(
    id="response_formatting",
    name="Response Formatting",
    description="Transforms raw SQL results into friendly, human-readable answers.",
    tags=["formatting", "nlp", "presentation"],
    examples=[
        "There are 3,503 tracks in the Chinook database.",
        "The top-selling artist is Iron Maiden with 21 albums.",
    ],
)

orchestrator_skill = AgentSkill(
    id="multi_agent_orchestration",
    name="Multi-Agent Orchestration",
    description="Orchestrates Planner, SQL, and Response agents to answer music database questions end-to-end.",
    tags=["a2a", "orchestration", "multi-agent", "chinook"],
    examples=[
        "How many tracks are in the database?",
        "What are the top 3 selling artists?",
    ],
)

# ── Agent Cards ─────────────────────────────────────────────────────────────

planner_agent_card = AgentCard(
    name="Planner Agent",
    description="Analyzes user queries and creates structured execution plans for the SQL Agent.",
    url="http://localhost:9001/",  # Planner agent endpoint
    version="1.0.0",
    defaultInputModes=["text"],
    defaultOutputModes=["text"],
    capabilities=AgentCapabilities(streaming=False, pushNotifications=False, stateTransitionHistory=True),
    skills=[planner_skill],
    authentication=AgentAuthentication(schemes=["apiKey"]),
)

sql_agent_card = AgentCard(
    name="SQL Agent",
    description="Executes schema discovery and SQL queries on the Chinook database using tools.",
    url="http://localhost:9002/",  # SQL agent endpoint
    version="1.0.0",
    defaultInputModes=["text"],
    defaultOutputModes=["text"],
    capabilities=AgentCapabilities(streaming=False, pushNotifications=False, stateTransitionHistory=True),
    skills=[sql_skill],
    authentication=AgentAuthentication(schemes=["apiKey"]),
)

response_agent_card = AgentCard(
    name="Response Agent",
    description="Formats raw SQL results into friendly, user-facing answers.",
    url="http://localhost:9003/",  # Response agent endpoint
    version="1.0.0",
    defaultInputModes=["text"],
    defaultOutputModes=["text"],
    capabilities=AgentCapabilities(streaming=False, pushNotifications=False, stateTransitionHistory=True),
    skills=[response_skill],
    authentication=AgentAuthentication(schemes=["apiKey"]),
)

# Orchestrator card (represents the entire A2A system)
a2a_orchestrator_card = AgentCard(
    name="Chinook A2A Orchestrator",
    description="Multi-agent system that answers questions about the Chinook music database using coordinated Planner, SQL, and Response agents.",
    url="http://localhost:9000/",  # Orchestrator endpoint
    version="1.0.0",
    defaultInputModes=["text"],
    defaultOutputModes=["text"],
    capabilities=AgentCapabilities(streaming=False, pushNotifications=False, stateTransitionHistory=True),
    skills=[orchestrator_skill],
    authentication=AgentAuthentication(schemes=["apiKey"]),
)

# All agent cards in the system
AGENT_CARDS = {
    "planner_agent": planner_agent_card,
    "sql_agent": sql_agent_card,
    "response_agent": response_agent_card,
    "orchestrator": a2a_orchestrator_card,
}


# ============================================================================
# A2A STATE (Structured message-passing between agents)
# ============================================================================

class A2AState(TypedDict):
    """State shared between agents via explicit message passing."""
    user_query: str                                        # Original user question
    plan: str                                              # Planner's structured plan
    sql_results: str                                       # SQL Agent's raw results
    final_answer: str                                      # Response Agent's formatted answer
    agent_messages: Annotated[list, operator.add]          # Message log between agents
    tool_calls_count: int                                  # Total tool calls made
    error: str                                             # Error message if any


# ============================================================================
# AGENT SYSTEM PROMPTS
# ============================================================================

PLANNER_SYSTEM_PROMPT = """You are the Planner Agent in a multi-agent system for querying the Chinook music database.

YOUR ROLE: Analyze the user's question and produce a clear, structured plan for the SQL Agent.

YOUR OUTPUT must be a structured plan that includes:
1. What the user is asking for (restate in precise terms)
2. What tables are likely needed (based on your knowledge of typical music databases)
3. What type of SQL operations are needed (COUNT, JOIN, GROUP BY, ORDER BY, etc.)
4. Step-by-step instructions for the SQL Agent

IMPORTANT RULES:
- Do NOT write SQL yourself — that's the SQL Agent's job
- Do NOT try to answer the question — just plan what needs to be done
- Be specific about what data should be retrieved
- If the question is off-topic (not about a music database), say so clearly in your plan
- Keep your plan concise and actionable

Example plan:
"The user wants to know how many tracks are in the database.
Tables needed: Track
Operations: COUNT query on Track table
Steps: 1) List available tables to confirm Track exists 2) Get schema of Track table 3) Run COUNT(*) on Track table"
"""

SQL_AGENT_SYSTEM_PROMPT = """You are the SQL Agent in a multi-agent system for querying the Chinook music database.

YOUR ROLE: Execute a plan by discovering the schema and running SQL queries using the provided tools.

PROCESS:
1. FIRST use `list_tables` to see what tables are available
2. THEN use `get_schema` to understand the structure of relevant tables mentioned in the plan
3. FINALLY use `execute_sql` to query the data based on the plan

SQL BEST PRACTICES:
- When counting unique items (like albums, artists), ALWAYS use COUNT(DISTINCT column_name)
- Album table does NOT have GenreId — Genre is linked through Track table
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

Return the RAW query results — do NOT format them for the user. Another agent will handle formatting.
"""

RESPONSE_AGENT_SYSTEM_PROMPT = """You are the Response Agent in a multi-agent system for querying the Chinook music database.

YOUR ROLE: Take raw SQL results and format them into a clear, friendly, user-facing answer.

You will receive:
1. The original user question
2. The plan that was executed
3. The raw SQL results

YOUR OUTPUT must be:
- A friendly, conversational answer that directly addresses the user's question
- Include the relevant numbers/data from the SQL results
- Add brief context or explanation when helpful
- If the results indicate an error or off-topic question, respond appropriately

IMPORTANT:
- Do NOT make up data — only use what's in the SQL results
- Be concise but complete
- Use a friendly, musical tone (you're a music store assistant named Melody)
"""


# ============================================================================
# AGENT NODES (each with independent LLM reasoning)
# ============================================================================

def create_planner_agent_node():
    """Create the Planner Agent node with its own LLM."""
    planner_llm = ChatOllama(model=OLLAMA_MODEL, temperature=0.3)

    def planner_agent(state: A2AState) -> dict:
        """Planner Agent: Analyzes query and creates a structured plan."""
        user_query = state["user_query"]

        # Independent reasoning via own LLM
        messages = [
            SystemMessage(content=PLANNER_SYSTEM_PROMPT),
            HumanMessage(content=f"Create a plan to answer this user question:\n\n{user_query}")
        ]

        response = planner_llm.invoke(messages)
        plan = response.content if response.content else "Unable to create plan."

        # Structured message to SQL Agent
        agent_msg = {
            "from": "planner_agent",
            "to": "sql_agent",
            "timestamp": datetime.now().isoformat(),
            "content": plan,
            "message_type": "plan"
        }

        return {
            "plan": plan,
            "agent_messages": [agent_msg]
        }

    return planner_agent


def create_sql_agent_node():
    """Create the SQL Agent node with its own LLM and tool access."""
    sql_llm = ChatOllama(model=OLLAMA_MODEL, temperature=0.1).bind_tools(SQL_TOOLS)

    def sql_agent(state: A2AState) -> dict:
        """SQL Agent: Executes plan using tools in a multi-step loop."""
        plan = state["plan"]
        user_query = state["user_query"]

        # Build initial message for the SQL Agent's reasoning loop
        inner_messages = [
            SystemMessage(content=SQL_AGENT_SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Execute this plan to answer the user's question.\n\n"
                f"USER QUESTION: {user_query}\n\n"
                f"PLAN:\n{plan}\n\n"
                f"Start by listing tables, then get relevant schemas, then execute SQL."
            ))
        ]

        tool_calls_count = 0
        sql_results = ""

        # Multi-step tool-calling loop (SQL Agent's own reasoning loop)
        for iteration in range(SQL_AGENT_MAX_ITERATIONS):
            response = sql_llm.invoke(inner_messages)
            inner_messages.append(response)

            # Check if LLM wants to call tools
            if hasattr(response, "tool_calls") and response.tool_calls:
                # Execute each tool call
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
                # No tool calls — agent is done reasoning, use this as final output
                sql_results = response.content if response.content else "No results obtained."
                break
        else:
            # Hit max iterations, extract whatever we have
            sql_results = response.content if response.content else "Max iterations reached without results."

        # Structured message to Response Agent
        agent_msg = {
            "from": "sql_agent",
            "to": "response_agent",
            "timestamp": datetime.now().isoformat(),
            "content": sql_results[:2000],  # Truncate very long results
            "message_type": "sql_results",
            "tool_calls_made": tool_calls_count
        }

        return {
            "sql_results": sql_results,
            "tool_calls_count": tool_calls_count,
            "agent_messages": [agent_msg]
        }

    return sql_agent


def create_response_agent_node():
    """Create the Response Agent node with its own LLM."""
    response_llm = ChatOllama(model=OLLAMA_MODEL, temperature=0.5)

    def response_agent(state: A2AState) -> dict:
        """Response Agent: Formats results into user-friendly answer."""
        user_query = state["user_query"]
        plan = state["plan"]
        sql_results = state["sql_results"]

        # Independent reasoning via own LLM
        messages = [
            SystemMessage(content=RESPONSE_AGENT_SYSTEM_PROMPT),
            HumanMessage(content=(
                f"Format the following SQL results into a friendly answer.\n\n"
                f"USER QUESTION: {user_query}\n\n"
                f"PLAN EXECUTED:\n{plan}\n\n"
                f"RAW SQL RESULTS:\n{sql_results}"
            ))
        ]

        response = response_llm.invoke(messages)
        final_answer = response.content if response.content else "I couldn't generate a response."

        # Structured message log
        agent_msg = {
            "from": "response_agent",
            "to": "user",
            "timestamp": datetime.now().isoformat(),
            "content": final_answer[:500],
            "message_type": "final_answer"
        }

        return {
            "final_answer": final_answer,
            "agent_messages": [agent_msg]
        }

    return response_agent


# ============================================================================
# GRAPH CONSTRUCTION
# ============================================================================

def build_a2a_graph():
    """Build and compile the A2A multi-agent StateGraph.

    Flow: START → planner_agent → sql_agent → response_agent → END
    """
    graph = StateGraph(A2AState)

    # Add agent nodes (each with independent LLM)
    graph.add_node("planner_agent", create_planner_agent_node())
    graph.add_node("sql_agent", create_sql_agent_node())
    graph.add_node("response_agent", create_response_agent_node())

    # Define edges (A2A communication flow)
    graph.set_entry_point("planner_agent")
    graph.add_edge("planner_agent", "sql_agent")
    graph.add_edge("sql_agent", "response_agent")
    graph.add_edge("response_agent", END)

    return graph.compile()


# ============================================================================
# PUBLIC API
# ============================================================================

def run_a2a_query(graph, query: str, verbose: bool = False) -> dict:
    """Run a single query through the A2A multi-agent system.

    Args:
        graph: Compiled A2A StateGraph
        query: User question
        verbose: Print progress info

    Returns:
        dict with: response, latency, tool_calls, agent_messages, error
    """
    start_time = time.time()

    try:
        initial_state = {
            "user_query": query,
            "plan": "",
            "sql_results": "",
            "final_answer": "",
            "agent_messages": [],
            "tool_calls_count": 0,
            "error": "",
        }

        result = graph.invoke(initial_state)
        end_time = time.time()

        response = result.get("final_answer", "")
        tool_calls = result.get("tool_calls_count", 0)
        agent_messages = result.get("agent_messages", [])

        if verbose:
            print(f"\n{'='*60}")
            print(f"Query: {query}")
            print(f"{'='*60}")
            print(f"Latency: {end_time - start_time:.2f}s")
            print(f"Tool Calls: {tool_calls}")
            print(f"Agent Messages: {len(agent_messages)}")
            for msg in agent_messages:
                print(f"  [{msg['from']} → {msg['to']}] {msg['content'][:80]}...")
            print(f"\nFinal Answer:\n{response[:500]}")
            print(f"{'='*60}\n")

        return {
            "response": response,
            "latency": end_time - start_time,
            "tool_calls": tool_calls,
            "agent_messages": agent_messages,
            "error": None,
        }

    except Exception as e:
        end_time = time.time()
        if verbose:
            print(f"[ERROR] {e}")
        return {
            "response": "",
            "latency": end_time - start_time,
            "tool_calls": 0,
            "agent_messages": [],
            "error": str(e),
        }


# ============================================================================
# A2A TRACED AGENT (compatible with benchmark pipeline)
# ============================================================================

@dataclass
class A2ATrace:
    """Execution trace for A2A multi-agent system."""
    trace_id: str
    question: str
    start_time: float
    end_time: Optional[float] = None
    total_duration_ms: Optional[float] = None
    agent_messages: List[Dict] = field(default_factory=list)
    tool_calls_count: int = 0
    plan: str = ""
    sql_results: str = ""
    final_output: str = ""
    error: Optional[str] = None

    def to_dict(self) -> Dict:
        """Convert trace to structured dictionary."""
        # Estimate tokens from character counts
        plan_chars = len(self.plan)
        sql_chars = len(self.sql_results)
        answer_chars = len(self.final_output)
        question_chars = len(self.question)

        # Each agent call involves input + output chars
        total_input_chars = question_chars + plan_chars + sql_chars  # Approximate
        total_output_chars = plan_chars + sql_chars + answer_chars

        input_tokens = total_input_chars // 4
        output_tokens = total_output_chars // 4

        return {
            "thread_id": "1",
            "timestamp": datetime.fromtimestamp(self.start_time).isoformat(),
            "trace_enabled": True,
            "agent_type": "A2A",
            "total_duration_ms": round(self.total_duration_ms, 2) if self.total_duration_ms else 0,

            "agent_transfers": [
                {"from_node": "start", "to_node": "planner_agent", "transition_type": "entry_point"},
                {"from_node": "planner_agent", "to_node": "sql_agent", "transition_type": "plan_handoff"},
                {"from_node": "sql_agent", "to_node": "response_agent", "transition_type": "results_handoff"},
                {"from_node": "response_agent", "to_node": "end", "transition_type": "completion"},
            ],

            "message_transfers": self.agent_messages,

            "token_usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "reasoning_tokens": 0,
                "total_tokens": input_tokens + output_tokens,
            },

            "nodes_executed": [
                {"node_name": "planner_agent", "execution_count": 1},
                {"node_name": "sql_agent", "execution_count": 1,
                 "tool_calls": self.tool_calls_count},
                {"node_name": "response_agent", "execution_count": 1},
            ],

            "edges_traversed": [
                "start -> planner_agent",
                "planner_agent -> sql_agent",
                "sql_agent -> response_agent",
                "response_agent -> end",
            ],

            "config": {"trace": True, "recursion_limit": 25},
            "question": self.question,
            "plan": self.plan[:500],
            "sql_results": self.sql_results[:500],
            "final_output": self.final_output,
            "error": self.error,

            "metrics": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": input_tokens + output_tokens,
                "total_tool_calls": self.tool_calls_count,
                "total_agent_transfers": 3,  # planner→sql, sql→response, response→user
                "total_llm_calls": 3 + self.tool_calls_count,  # 3 agents + tool-calling iterations
                "input_chars": total_input_chars,
                "output_chars": total_output_chars,
            },
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, default=str)

    def to_csv_row(self) -> Dict:
        d = self.to_dict()
        metrics = d["metrics"]
        return {
            "agent_type": "A2A",
            "trace_id": self.trace_id,
            "question": self.question,
            "total_duration_ms": round(self.total_duration_ms, 2) if self.total_duration_ms else 0,
            "input_tokens": metrics["input_tokens"],
            "output_tokens": metrics["output_tokens"],
            "total_tokens": metrics["total_tokens"],
            "total_tool_calls": metrics["total_tool_calls"],
            "total_agent_transfers": metrics["total_agent_transfers"],
            "total_llm_calls": metrics["total_llm_calls"],
            "input_chars": metrics["input_chars"],
            "output_chars": metrics["output_chars"],
        }


class A2ATracedAgent:
    """Wrapper for traced execution, compatible with benchmarking pipeline."""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.graph = build_a2a_graph()

    def execute_with_trace(self, question: str) -> tuple:
        """Execute and return (response, trace)."""
        trace = A2ATrace(
            trace_id=str(uuid.uuid4()),
            question=question,
            start_time=time.time(),
        )

        result = run_a2a_query(self.graph, question, verbose=self.verbose)

        trace.end_time = time.time()
        trace.total_duration_ms = (trace.end_time - trace.start_time) * 1000
        trace.agent_messages = result.get("agent_messages", [])
        trace.tool_calls_count = result.get("tool_calls", 0)
        trace.final_output = result.get("response", "")
        trace.error = result.get("error")

        # Extract plan and sql_results from agent messages
        for msg in trace.agent_messages:
            if msg.get("message_type") == "plan":
                trace.plan = msg.get("content", "")
            elif msg.get("message_type") == "sql_results":
                trace.sql_results = msg.get("content", "")

        return trace.final_output, trace


# ============================================================================
# MAIN (standalone test)
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("   A2A Multi-Agent System — Standalone Test")
    print("=" * 60)

    # ── Print Agent Cards ───────────────────────────────────────
    print("\n" + "─" * 60)
    print("   📇 Agent Cards (Google A2A Protocol)")
    print("─" * 60)
    for agent_name, card in AGENT_CARDS.items():
        print(f"\n  ▸ {card.name} (v{card.version})")
        print(f"    URL:          {card.url}")
        print(f"    Description:  {card.description}")
        print(f"    Input/Output: {card.defaultInputModes} → {card.defaultOutputModes}")
        print(f"    Skills:       {[s.name for s in card.skills]}")
        print(f"    Auth:         {card.authentication.schemes}")
    print("\n  Full JSON for orchestrator:")
    print(a2a_orchestrator_card.to_json(indent=4))

    # ── Run test queries ────────────────────────────────────────
    print("\n" + "─" * 60)
    print("   🔬 Running Test Queries")
    print("─" * 60)

    graph = build_a2a_graph()

    test_queries = [
        "How many tracks are in the database?",
        "What tables exist in this database?",
        "What is the capital of France?",
    ]

    for query in test_queries:
        print(f"\n{'─'*60}")
        result = run_a2a_query(graph, query, verbose=True)

    print("\n" + "=" * 60)
    print("   A2A Standalone Test Complete")
    print("=" * 60 + "\n")

