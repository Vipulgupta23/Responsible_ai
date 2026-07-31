from typing import TypedDict, List
from langgraph.graph import StateGraph, END

from persona import PERSONA
from model import run_llm
from tools import SQLiteTool


db = SQLiteTool("chinook.db")


class AgentState(TypedDict):
    messages: List[str]   # conversation history
    sql: str              # generated SQL
    result: str           # SQL query result

# -------------------------------
# Schema Hint (Grounding)
# -------------------------------
SCHEMA_HINT = """
Database schema (SQLite):

Artist(ArtistId, Name)
Album(AlbumId, Title, ArtistId)
Track(TrackId, Name, AlbumId, GenreId, MediaTypeId, Composer, Milliseconds, Bytes, UnitPrice)
Genre(GenreId, Name)
MediaType(MediaTypeId, Name)
Playlist(PlaylistId, Name)
PlaylistTrack(PlaylistId, TrackId)
Customer(CustomerId, FirstName, LastName, Country, SupportRepId)
Employee(EmployeeId, FirstName, LastName, Title)
Invoice(InvoiceId, CustomerId, InvoiceDate, Total)
InvoiceLine(InvoiceLineId, InvoiceId, TrackId, UnitPrice, Quantity)
"""

# -------------------------------
# Node 1: Chat / Reasoning
# -------------------------------
def chat_node(state: AgentState):

    history = "\n".join(state["messages"])

    prompt = f"""
{PERSONA}

{SCHEMA_HINT}

Instructions:
- You are working with a DIGITAL MUSIC STORE database.
- Use SQLite syntax only.
- Use JOINs when required.
- If a database query is needed, output ONLY SQL inside <SQL></SQL>.
- Do NOT explain the SQL.
- If no database access is required, answer directly.

Conversation so far:
{history}

Assistant:
"""

    response = run_llm(prompt)

    # Check for SQL
    if "<SQL>" in response and "</SQL>" in response:
        sql = response.split("<SQL>")[1].split("</SQL>")[0].strip()
        print(" SQL generated:\n", sql)
        return {
            "messages": state["messages"] + [response],
            "sql": sql,
            "result": ""
        }

    return {
        "messages": state["messages"] + [response],
        "sql": "",
        "result": ""
    }

# -------------------------------
# Node 2: SQL Execution (Tool)
# -------------------------------
def sql_node(state: AgentState):
    print(" Running SQL...")
    try:
        result = db.run(state["sql"])
        return {"result": str(result)}
    except Exception as e:
        return {"result": f"SQL Error: {e}"}

# -------------------------------
# Node 3: Final Answer
# -------------------------------
def answer_node(state: AgentState):
    if state.get("result"):
        # We have SQL results, generate final answer
        prompt = f"""
You queried the Chinook music store database and obtained the following result:

{state["result"]}

Now answer the user's question clearly and concisely.
Do not mention SQL or databases in the answer.
"""
        final_answer = run_llm(prompt)
        return {
            "messages": state["messages"] + [final_answer],
            "sql": "",
            "result": ""
        }
    else:
       
        return {
            "messages": state["messages"],
            "sql": "",
            "result": ""
        }

# -------------------------------
# Router
# -------------------------------
def route(state: AgentState):
    if state.get("sql"):
        return "sql"
    return "answer"

# -------------------------------
# LangGraph Definition
# -------------------------------
graph = StateGraph(AgentState)

graph.add_node("chat", chat_node)
graph.add_node("sql", sql_node)
graph.add_node("answer", answer_node)

graph.set_entry_point("chat")

graph.add_conditional_edges(
    "chat",
    route,
    {
        "sql": "sql",
        "answer": "answer"
    }
)

graph.add_edge("sql", "answer")
graph.add_edge("answer", END)

agent = graph.compile()

# -------------------------------
# Run Loop
# -------------------------------
if __name__ == "__main__":
    state: AgentState = {
        "messages": [],
        "sql": "",
        "result": ""
    }


    while True:
        try:
            user_input = input("User: ")
            state["messages"].append(f"User: {user_input}")
            state = agent.invoke(state)
            print("\nAssistant:", state["messages"][-1], "\n")
        except KeyboardInterrupt:
            break