import os
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, ToolMessage, HumanMessage
from backend.graph.state import CineAgentState
from backend.tools.all_tools import search_web, format_script
from backend.memory.memory_manager import compress_messages, long_term_memory 
from datetime import datetime


load_dotenv()

llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL"),
    temperature=0.7
)

conservation = {}
tools_map={
    "search_web":search_web,
    "format_script": format_script
}
tools=[search_web, format_script]
llm_with_tools = llm.bind_tools(tools)


def script_agent(state : CineAgentState) -> dict:
    print("✍️  Script agent thinking...")

    messages = state["messages"]

    messages = compress_messages(messages)

    if not any(isinstance(m, SystemMessage) for m in messages):
        # Search long-term memory for relevant context
        user_request = state["messages"][0].content
        memories = long_term_memory.search(user_request, k=2)

        # Build memory context string
        memory_context = ""
        if memories:
            memory_context = "\n\nRelevant context from past sessions:\n"
            for mem in memories:
                if mem["similarity"] < 1.0:  # only use highly relevant
                    memory_context += f"- {mem['content'][:200]}\n"

        messages = [SystemMessage(content=f"""You are CineAgent, an expert video script writer.
        Today's date is {datetime.now().strftime("%B %d, %Y")}.
                You MUST follow these steps in order:
                Step 1: ALWAYS call search_web first to research the topic
                Step 2: ALWAYS call format_script to structure the final output

                Never skip either tool. Always use both in sequence.
                {memory_context}""")] + messages
    
    response = llm_with_tools.invoke(messages)

    return {
        "messages" : [response]
    }


def tool_runner(state : CineAgentState) -> dict:
    print("🔧 Tool runner executing...")

    last_message = state["messages"][-1]
    tool_messages = []

    for tool_call in last_message.tool_calls:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]

        print(f"   Running: {tool_name}({tool_args})")
        result = tools_map[tool_name].invoke(tool_args)

        tool_messages.append(ToolMessage(
            content=result,
            tool_call_id=tool_call["id"]
        ))

    return {"messages": tool_messages}

def creative_director(state: CineAgentState) -> dict:
    print("\n🎨 Creative Director reviewing...")
    # Plain LLM — no tools needed here

    script_content = ""
    for msg in reversed(state["messages"]):
        if hasattr(msg, "content") and "SCENE" in str(msg.content):
            script_content = msg.content
            break

    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL"),
        temperature=0.8,
    )

    # Get the last AI response (the formatted script)
    last_message = state["messages"][-1]

    messages = [
        SystemMessage(content="""You are a Creative Director for video content.
Review the script and provide specific guidance on:
- Tone and energy (is it engaging enough?)
- Visual storytelling (are the scenes vivid?)
- Hook strength (does it grab attention in first 3 seconds?)
- Platform fit (does it match the target platform?)
Keep feedback concise — 3 to 4 bullet points maximum."""),
        HumanMessage(content=f"Review this script:\n\n{last_message.content}")
    ]

    response = llm.invoke(messages)
    print(f"   → Creative notes ready")

    return {
        "messages": [response],
        "creative_notes": response.content,
        "final_script": script_content
    }

def title_agent(state: CineAgentState) -> dict:
    print("\n🏷️  Title Agent generating titles...")
    script_content = state.get("final_script", "")
    creative_notes = state.get("creative_notes", "")

    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL"),
        temperature=0.8,
    )

    messages = [
        SystemMessage(content="""You are a viral video title specialist.
Generate exactly 3 catchy titles for this video script.
Rules:
- Each title must be under 60 characters
- Use power words, numbers, or questions
- Match the platform and tone
- Format as a numbered list: 1. 2. 3."""),
        HumanMessage(content=f"""Script:
{script_content}

Creative notes:
{creative_notes}

Generate 3 titles:""")
    ]

    response = llm.invoke(messages)
    print(f"   → Titles generated")

    # ── Save completed script to long-term memory ──────
    if script_content:
        user_request = state["messages"][0].content
        long_term_memory.save_script(
            title=user_request[:50],
            script=script_content,
        )
        print(f"   → Script saved to long-term memory ✅")

    return {
        "messages": [response],
        "titles": response.content,
    }


def should_use_tools(state: CineAgentState) -> str:
    last_message = state["messages"][-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        print(" -> Routing to tool_runner")
        return "tool_runner"

    print(" -> Routing to creative_director")
    return "creative_director"


# ── Build the Graph ────────────────────────────────────
def build_graph():
    graph = StateGraph(CineAgentState)

    # Add nodes
    graph.add_node("script_agent", script_agent)
    graph.add_node("tool_runner", tool_runner)
    graph.add_node("creative_director", creative_director)
    graph.add_node("title_agent", title_agent)

    # Add edges
    graph.add_edge(START, "script_agent")
    graph.add_conditional_edges("script_agent", should_use_tools,{
            "tool_runner": "tool_runner",
            "creative_director": "creative_director",
        })
    graph.add_edge("tool_runner", "script_agent")
    graph.add_edge("creative_director", "title_agent")
    graph.add_edge("title_agent", END)

    return graph.compile()


cineagent_graph = build_graph()