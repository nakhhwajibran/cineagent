from typing import Annotated
from typing import TypedDict
from langchain_core.messages import BaseMessage, HumanMessage
import operator


class MovieState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    short_review : str
    sentiment : str


def create_initial_state(user_query : str) -> dict:
    return {
        'messages' : [HumanMessage(content=user_query)],
        'short_view' : "",
        'sentiment' : ""
    }