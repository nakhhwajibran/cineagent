from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
import os
from backend.graph.movieState import MovieState
from backend.tools.all_tools import search_web
from langchain_core.messages import SystemMessage, ToolMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

load_dotenv()

tools = [search_web]
tools_map = {
    'search_web':search_web
}

llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL"),
    temperature=0
)

llm_with_tools = llm.bind_tools(tools)

def get_llm():
    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL"),
        temperature=0
    )

    return llm

def movie_agent(state : MovieState) -> dict:
    messages = state["messages"]

    if not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content="""You are MovieAgent, an expert movie reviewer.
            You MUST follow these steps:
            Step 1: ALWAYS call search_web to research the movie first
            Step 2: Write a short honest review based on what you found
            Never skip the search step.""")] + messages
        
    response = llm_with_tools.invoke(messages)

    return {
        "messages" : [response]
    }


def tool_runner(state : MovieState) -> dict:
    last_message = state["messages"][-1]
    tool_messages = []

    for tool_message in last_message.tool_calls:
        tool_name = tool_message['name']
        tool_args = tool_message['args']

        result = tools_map[tool_name].invoke(tool_args)

        tool_messages.append(ToolMessage(content=result, tool_call_id=tool_message["id"]))
    
    return {
        'messages' :tool_messages,
    }

def review_writer(state : MovieState) -> dict:
    search_result = ""
    llm = get_llm()

    for msg in reversed(state['messages']):
        if isinstance(msg, ToolMessage):
            search_result= msg.content
            break

    messages = [SystemMessage(content="""
        You are MovieAgent, an expert movie reviewer.
        Write a concise and short review for the movie. 
                              """)]
    
    messages.append(HumanMessage(content=search_result))

    response = llm.invoke(messages)

    return {
        'messages' : [response],
        'short_review' : response.content
    }


def sentiment_agent(state: MovieState) -> dict:
    short_review = state['short_review']

    llm = get_llm()

    messages = [SystemMessage(content=f"""
        You are MovieAgent, an expert movie reviewer.
        Give me a sentiment of movie review.
        Output should be from this keyword: positive, negative or mixed
                              
        Movie review : `{short_review}`
                              """)]
    
    response = llm.invoke(messages)

    return {
        'messages' : [response],
        'sentiment' : response.content,
    }

def should_use_tools(state: MovieState) -> str:
    last_message = state["messages"][-1]

    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        print(" -> Routing to tool_runner")
        return "tool_runner"

    print(" -> Routing to review_writer")
    return "review_writer"

def build_graph():
    graph = StateGraph(MovieState)
    graph.add_node('movie_agent',movie_agent)
    graph.add_node('sentiment_agent',sentiment_agent)
    graph.add_node('review_writer',review_writer)
    graph.add_node('tool_runner',tool_runner)
    
    graph.add_edge(START,"movie_agent")
    graph.add_edge("tool_runner", "movie_agent")
    graph.add_edge("review_writer", "sentiment_agent")
    graph.add_edge("sentiment_agent", END)

    graph.add_conditional_edges("movie_agent", should_use_tools, {
        "tool_runner": "tool_runner",
        "review_writer": "review_writer",
    })

    return graph.compile()
                    

movie_graph = build_graph()


