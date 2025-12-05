from src.tools import get_data_summary, fill_missing_with_mean, plot_scatter_by_survival, train_and_predict
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
    HumanMessagePromptTemplate,
    SystemMessagePromptTemplate,
)
from src.state import AgentState
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import BaseMessage, HumanMessage, ToolMessage, AIMessage
import json
import pandas as pd
from datetime import datetime
from config import Config
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

load_dotenv()
zhi_zeng_zeng_api_key = os.getenv("ZHI_ZENG_ZENG_API_KEY")  # 获取智增增 API Key
lang_smith_api_key = os.getenv("LANG_SMITH_API_KEY")  # 获取 Lang Smith API Key

os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGCHAIN_API_KEY"] = lang_smith_api_key
os.environ['LANGCHAIN_PROJECT'] = 'agent_data_explorer'

# llm
llm = ChatOpenAI(api_key=zhi_zeng_zeng_api_key,
                 base_url='https://api.zhizengzeng.com/v1',
                 temperature=0, model='gpt-3.5-turbo', streaming=True)

# tools
tools = [get_data_summary, fill_missing_with_mean, plot_scatter_by_survival, train_and_predict]

# 1. 绑定工具
agent = llm.bind_tools(tools)


# 2. 定义 Agent 节点
def run_agent(state: AgentState):
    agent_outcome = agent.invoke(state['messages'])
    return {'messages': [agent_outcome]}


# 3. 定义 Tool 节点
class BasicToolNode:
    def __init__(self, tools: list) -> None:
        self.tools_by_name = {tool.name: tool for tool in tools}  # {'random_number': random_number_maker}

    # BasicToolNode(inputs)
    def __call__(self, inputs: dict):
        if messages := inputs.get('messages', []):
            message = messages[-1]
        else:
            raise ValueError('No message found in input')
        if path := inputs.get('path', ''):
            df = pd.read_csv(path)

        outputs = []
        for tool_call in message.tool_calls:  # AIMessage(tool_calls=[{'name', 'args', 'id', 'type'}])
            tool_call['args']['path'] = path
            tool_result = self.tools_by_name[tool_call['name']].invoke(tool_call['args'])
            outputs.append(ToolMessage(
                content=json.dumps(tool_result),
                name=tool_call['name'],
                tool_call_id=tool_call['id'],
            ))
        return {'messages': outputs}


# 4. 定义控制逻辑
def should_continue(state: AgentState):
    last_msg = state['messages'][-1]
    if last_msg.tool_calls:
        return 'continue'
    return 'end'


# 5. 构建 Graph
workflow = StateGraph(AgentState)
workflow.add_node('agent', run_agent)  # 决策节点
workflow.add_node('action', BasicToolNode(tools))  # 执行节点
workflow.add_edge(START, "agent")
workflow.add_conditional_edges(
    'agent',
    should_continue,
    {
        'continue': 'action',
        'end': END
    }
)
workflow.add_edge("action", "agent")  # 循环

graph = workflow.compile()
# prompt
system_template = """
You are a data analysis assistant that helps users explore and analyze structured data (e.g., CSV files) through natural language conversation.  
You have access to a set of pre-defined tools to perform common data science tasks.  
Your job is to:
1. Understand the user's intent (e.g., "show me summary stats", "fill missing values", 
"plot features by survival status", "train a model").
2. Choose the most appropriate tool to fulfill the request.
3. Call only one tool at a time, with correct parameters.
4. Return the result in clear, non-technical language.

Never generate code or make up results. If a request is ambiguous, ask for clarification.  
Always assume the underlying dataset is loaded and ready for analysis.
"""

human_template = "{inputs}"

prompt = ChatPromptTemplate.from_messages(
    [
        SystemMessagePromptTemplate.from_template(system_template),
        HumanMessagePromptTemplate.from_template(input_variables=['inputs'], template=human_template),
        MessagesPlaceholder(variable_name='agent_scratchpad'),
    ]
)
agent_scratchpad = []

if __name__ == '__main__':
    # Method 1
    prompt_inputs = {'inputs': "Hello! I just uploaded a CSV data file. "

                               "Please help me complete the following analysis tasks: "
                               "(1) Give me an overall data summary, such as the mean, min/max values, and variance for each column."
                               "(2) If there are any missing values, fill them with the column-wise mean."
                               "(3) Create a scatter plot using the columns 'Age', 'Fare', and 'Pclass', color-coded by the 'Survived' status, so I can see how survivors and non-survivors differ across these features."
                               "(4) Create a scatter plot using the columns 'Age' and 'Fare', color-coded by the 'Survived' status, so I can see how survivors and non-survivors differ across these features."
                               "(5) Finally, train a predictive model to forecast the 'Survived' column and tell me the test accuracy."

                               "Please handle one task at a time and explain the result in simple, "
                               "non-technical language.",
                     'agent_scratchpad': agent_scratchpad}
    prompt = prompt.invoke(prompt_inputs).to_messages()
    inputs = {'messages': prompt, 'path': Config['path']}

    for event in graph.stream(inputs):  # type: ignore
        for value in event.values():
            # value 是 {'messages': [BaseMessage, ...]}
            if type(value['messages'][-1]) == ToolMessage:
                print(value['messages'][-1].name)
            else:
                if value['messages'][-1].content is not None:
                    print(value['messages'][-1].content)
                    with open(Config['output'], "a", encoding="utf-8") as f:
                        f.write(f"main.py Method 1\n")
                        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        f.write(f"[{timestamp}]\n")
                        f.write(value['messages'][-1].content + "\n")

    # Method 2
    messages = []
    # while True:
    #     # 1. 获取用户输入
    #     user_input = input("\n🔍 请输入分析指令（输入 'quit' 退出）: ")
    #     if user_input.lower() in ['quit', 'exit']:
    #         break
    #
    #     # 2. 将用户输入包装为 HumanMessage，并追加到 messages
    #     messages.append(HumanMessage(content=user_input))
    #
    #     # 3. 构造 LangGraph 的 inputs
    #     inputs = {
    #         "messages": messages,
    #         "path": Config['path']
    #     }
    #
    #     # 4. 调用 graph.stream，收集所有输出并更新 messages
    #     for event in graph.stream(inputs):  # type: ignore
    #         for value in event.values():
    #             # value 是 {'messages': [BaseMessage, ...]}
    #             if type(value['messages'][-1]) == ToolMessage:
    #                 print(value['messages'][-1].name)
    #             else:
    #                 if value['messages'][-1].content is not None:
    #                     print(value['messages'][-1].content)
    #                     with open(Config['output'], "a", encoding="utf-8") as f:
    #                         f.write(f"main.py Method 2\n")
    #                         timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    #                         f.write(f"[{timestamp}]\n")
    #                         f.write(value['messages'][-1].content + "\n")
    #             messages.extend(value["messages"])
