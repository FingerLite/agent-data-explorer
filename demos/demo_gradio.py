from langchain_core.messages import HumanMessage, ToolMessage
from config import Config
from src.main import graph
import gradio as gr

messages = []


def chat(user_input, history):
    global messages
    messages.append(HumanMessage(content=user_input))

    inputs = {"messages": messages, "path": Config['path']}
    for event in graph.stream(inputs):
        for value in event.values():
            if type(value['messages'][-1]) == ToolMessage:
                output = value['messages'][-1].name
            else:
                if value['messages'][-1].content is not None:
                    output = value['messages'][-1].content

            messages.extend(value["messages"])
    return output


gr.ChatInterface(
    chat,
    title="📊 数据探索 Agent",
    description="通过自然语言分析 CSV，支持摘要、填缺失、画图、训练模型"
).launch()
