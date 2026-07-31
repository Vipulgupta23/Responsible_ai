"""
ReactAgent Implementation for Music Store Assistant (Melody)
Uses LangGraph for workflow orchestration and LangChain for agent capabilities.
The prebuilt create_react_agent from langgraph.prebuilt combines both frameworks.
"""

import sqlite3
from typing import Optional
import matplotlib.pyplot as plt

from langgraph.prebuilt import create_react_agent
from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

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

This ensures you write accurate SQL queries based on the actual database structure.

Available tools:
- list_tables: Lists all tables in the database
- get_schema: Gets the schema (columns, types, sample data) for specific tables
- execute_sql: Executes SQL queries on the database
- generate_chart: Creates visualizations (genre_popularity, top_artists, sales_trend)

Be friendly and musical!"""


# TOOLS (same as StateGraph version)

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


@tool
def generate_chart(chart_type: str) -> str:
    """Generate a chart visualization.
    
    Args:
        chart_type: Type of chart - 'genre_popularity', 'top_artists', or 'sales_trend'
    """
    conn = sqlite3.connect(DATABASE_PATH)
    
    if chart_type == "genre_popularity":
        query = """
        SELECT g.Name, COUNT(il.InvoiceLineId) as Sold
        FROM Genre g
        JOIN Track t ON g.GenreId = t.GenreId
        JOIN InvoiceLine il ON t.TrackId = il.TrackId
        GROUP BY g.GenreId ORDER BY Sold DESC LIMIT 10
        """
        df = conn.execute(query).fetchall()
        labels, values = zip(*df) if df else ([], [])
        
        plt.figure(figsize=(10, 6))
        plt.barh(labels[::-1], values[::-1], color='steelblue')
        plt.xlabel('Tracks Sold')
        plt.title('Top 10 Genres by Popularity')
        plt.tight_layout()
        plt.savefig('chart_react.png', dpi=150)
        plt.close()
        
    elif chart_type == "top_artists":
        query = """
        SELECT ar.Name, COUNT(il.InvoiceLineId) as Sold
        FROM Artist ar
        JOIN Album al ON ar.ArtistId = al.ArtistId
        JOIN Track t ON al.AlbumId = t.AlbumId
        JOIN InvoiceLine il ON t.TrackId = il.TrackId
        GROUP BY ar.ArtistId ORDER BY Sold DESC LIMIT 10
        """
        df = conn.execute(query).fetchall()
        labels, values = zip(*df) if df else ([], [])
        
        plt.figure(figsize=(10, 6))
        plt.bar([l[:15] for l in labels], values, color='coral')
        plt.xticks(rotation=45, ha='right')
        plt.ylabel('Tracks Sold')
        plt.title('Top 10 Artists')
        plt.tight_layout()
        plt.savefig('chart_react.png', dpi=150)
        plt.close()
        
    elif chart_type == "sales_trend":
        query = """
        SELECT strftime('%Y-%m', InvoiceDate) as Month, SUM(Total) as Revenue
        FROM Invoice GROUP BY Month ORDER BY Month
        """
        df = conn.execute(query).fetchall()
        labels, values = zip(*df) if df else ([], [])
        
        plt.figure(figsize=(12, 5))
        plt.plot(labels, values, marker='o', color='green')
        plt.xticks(rotation=45, ha='right')
        plt.ylabel('Revenue ($)')
        plt.title('Monthly Sales Trend')
        plt.tight_layout()
        plt.savefig('chart_react.png', dpi=150)
        plt.close()
    else:
        conn.close()
        return f"Unknown chart type: {chart_type}. Available: genre_popularity, top_artists, sales_trend"
    
    conn.close()
    return f"Chart saved to chart_react.png"


# All available tools
TOOLS = [list_tables, get_schema, execute_sql, generate_chart]


def create_melody_react_agent():
    """Create and return the ReactAgent version of Melody using LangGraph's prebuilt create_react_agent."""
    llm = ChatOllama(model=OLLAMA_MODEL, temperature=0.7)
    
    # Create agent using LangGraph's prebuilt create_react_agent
    # This combines LangChain's agent capabilities with LangGraph's workflow
    agent = create_react_agent(
        model=llm,
        tools=TOOLS,
        prompt=SYSTEM_PROMPT  # System prompt to guide the agent
    )
    
    return agent


def run_query(agent, query: str, verbose: bool = True) -> dict:
    """
    Run a single query through the agent and return results with metrics.
    
    Returns:
        dict with keys: response, tool_calls, messages
    """
    import time
    
    start_time = time.time()
    
    result = agent.invoke({
        "messages": [HumanMessage(content=query)]
    })
    
    end_time = time.time()
    latency = end_time - start_time
    
    # Extract metrics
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
    
    if verbose:
        print(f"\n{'='*60}")
        print(f"Query: {query}")
        print(f"{'='*60}")
        print(f"Latency: {latency:.2f}s")
        print(f"Tool Calls: {tool_call_count}")
        print(f"\nResponse:\n{final_response}")
        print(f"{'='*60}\n")
    
    return {
        "query": query,
        "response": final_response,
        "latency": latency,
        "tool_calls": tool_call_count,
        "messages": messages
    }


def main():
    """Interactive chat mode for ReactAgent."""
    print("\n" + "=" * 60)
    print("   Melody - Music Store Assistant (ReactAgent Edition)")
    print("=" * 60)
    print("\nI can help you explore the Chinook music database!")
    print("Using LangGraph workflow + LangChain agent.\n")
    print("Commands:")
    print("  - Ask any question about the music store")
    print("  - Type 'quit' to exit")
    print("-" * 60 + "\n")
    
    agent = create_melody_react_agent()
    
    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input:
                continue
            if user_input.lower() == "quit":
                print("\nBye! Keep the music playing!")
                break
            
            result = run_query(agent, user_input)
            print(f"\nMelody: {result['response']}\n")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break


if __name__ == "__main__":
    main()
