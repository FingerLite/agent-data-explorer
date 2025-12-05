from typing import TypedDict, Annotated, Optional
from langgraph.graph.message import add_messages
import pandas as pd


# 定义状态模版
class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    path: Optional[str]
