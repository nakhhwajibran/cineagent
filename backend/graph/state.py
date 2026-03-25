from typing import Annotated
from typing_extensions import TypedDict
from langchain_core.messages import BaseMessage, HumanMessage
import operator

class CineAgentState(TypedDict):
    messages: Annotated[list[BaseMessage],operator.add]
    creative_notes: str
    titles : str
    final_script: str

def create_initial_state(user_request: str) -> dict:
    return {
        "messages": [HumanMessage(content=user_request)],
        "creative_notes" : "",
        "titles": "",
        "final_script": "",
    }


