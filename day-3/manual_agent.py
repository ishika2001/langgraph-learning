
from langchain_ollama import ChatOllama

from langgraph.graph import START, END, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from tool_agent import tools


llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)


llm_with_tools = llm.bind_tools(tools)


def agent(state: MessagesState):

    response = llm_with_tools.invoke(
        state["messages"]
    )

    return {
        "messages": [response]
    }


builder = StateGraph(MessagesState)


builder.add_node("agent", agent)

builder.add_node(
    "tools",
    ToolNode(tools)
)


builder.add_edge(START, "agent")

builder.add_conditional_edges(
    "agent",
    tools_condition
)

builder.add_edge("tools", "agent")


graph = builder.compile()


while True:

    question = input("\nYou: ")

    if question.lower() in ["exit", "quit"]:
        break

    result = graph.invoke({
        "messages": [
            {"role": "user", "content": question}
        ]
    })

    print("\nAgent:", result["messages"][-1].content)
