from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
import os
import uuid
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from backend.tools.all_tools import search_web
from backend.graph.state import create_initial_state
from backend.graph.workflow import cineagent_graph
from backend.evals.eval_engine import evaluate_output_quality, evaluate_tool_accuracy, evaluate_trajectory
from sse_starlette import EventSourceResponse
import asyncio
import json
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

class ScriptRequest(BaseModel):
    request: str
    session_id : str = "default"

app = FastAPI()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL"),
        temperature=0.7
    )

llm_with_tools = llm.bind_tools([search_web])

tools_map = {
    'search_web' : search_web
}

conversation = {}

@app.get("/")
def root():
    return {"message": "CineAgent is alive"}


@app.post("/generate")
async def generate(body : ScriptRequest):
    
    session_id = body.session_id or str(uuid.uuid4())
    initial_state = create_initial_state(body.request)
    
    config = {
        "configurable": {"thread_id" : session_id}
    }

    final_state = cineagent_graph.invoke(
        initial_state,
        config=config
    )
    
    output_quality = evaluate_output_quality(final_state)
    trajectory = evaluate_trajectory(final_state)
    tool_accuracy = evaluate_tool_accuracy(final_state)

    return {
        'session_id':session_id,
        'request': body.request,
        'final_script': final_state.get("final_script",""),
        'total_message': len(final_state["messages"]),
        'creative_notes' : final_state.get("creative_notes",""),
        "titles": final_state.get("titles", ""),
        "evaluate_trajectory" :  trajectory,
        "output_quality" : output_quality,
        "tool_accuracy" : tool_accuracy
    }



@app.get("/generate/stream")
async def generate_stream(request : str, session_id : str = None):
    effective_session_id = session_id or str(uuid.uuid4())

    async def event_generator():
        try:
            # Event 1: tell frontend we started
            current_node = ""

            yield {
                "data" : json.dumps({
                    "type" : "run_started",
                    "message" : "CineAgent starting...",
                    "session_id" : effective_session_id
                })
            }

            # Run the graph
            initial_state = create_initial_state(request)
            config = {"configurable" : {"thread_id" : effective_session_id}}


            async for event in cineagent_graph.astream_events(
                initial_state,
                config=config,
                version="v2"
            ):
                event_type = event.get("event")
                event_name = event.get("name", "")          # ← add this
                node_name = event.get("metadata", {}).get("langgraph_node", "")

                # Track current node from EITHER source
                if node_name:
                    current_node = node_name
                elif event_name in ["script_agent", "tool_runner", "creative_director", "title_agent"]:
                    current_node = event_name  

                #Agent started
                if event_type == "on_chain_start" and node_name:
                    yield {
                        "data" : json.dumps({
                            "type": "agent_start",
                            "agent" : current_node,
                            "message" : f"{current_node} is working..."
                        })
                    }
                
                # Token streaming
                elif event_type == "on_chat_model_stream":
                    chunk = event.get("data",{}).get("chunk")
                    if chunk and hasattr(chunk,"content") and chunk.content:
                        yield {
                            "data": json.dumps({
                                "type": "token",
                                "agent": current_node,
                                "token": chunk.content,
                            })
                        }

                # Tool called
                elif event_type == "on_tool_start":
                    yield {
                        "data": json.dumps({
                            "type": "tool_call",
                            "tool": event.get("name", ""),
                            "agent" : current_node,
                            "message": f"Calling {event.get('name', '')}...",
                        })
                    }
                
                # Tool finished
                elif event_type == "on_tool_end":
                    yield {
                        "data": json.dumps({
                            "type": "tool_result",
                            "agent" : current_node,
                            "tool": event.get("name", ""),
                            "message": f"{event.get('name', '')} complete",
                        })
                    }
                    
                await asyncio.sleep(0)

            # Final event
            yield {
                "data": json.dumps({
                    "type": "run_finished",
                    "message": "CineAgent complete!",
                })
            }
        
        except Exception as e:
            yield {
                "data" : json.dumps({
                    "type" : "error",
                    "message" : str(e),
                })
            }
    
    return EventSourceResponse(event_generator())