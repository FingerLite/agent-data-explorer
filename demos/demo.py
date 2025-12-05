from langchain_core.messages import HumanMessage, ToolMessage
from datetime import datetime
from config import Config
from src.main import graph

messages = []
while True:
    # 1. 获取用户输入
    user_input = input("\n🔍 请输入分析指令（输入 'quit' 退出）: ")
    if user_input.lower() in ['quit', 'exit']:
        break

    # 2. 将用户输入包装为 HumanMessage，并追加到 messages
    messages.append(HumanMessage(content=user_input))

    # 3. 构造 LangGraph 的 inputs
    inputs = {
        "messages": messages,
        "path": Config['path']
    }

    # 4. 调用 graph.stream，收集所有输出并更新 messages
    for event in graph.stream(inputs):  # type: ignore
        for value in event.values():
            # value 是 {'messages': [BaseMessage, ...]}
            if type(value['messages'][-1]) == ToolMessage:
                print(value['messages'][-1].name)
            else:
                if value['messages'][-1].content is not None:
                    print(value['messages'][-1].content)
                    with open(Config['output'], "a", encoding="utf-8") as f:
                        f.write(f"demo.py\n")
                        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        f.write(f"[{timestamp}]\n")
                        f.write(value['messages'][-1].content + "\n")
            messages.extend(value["messages"])
