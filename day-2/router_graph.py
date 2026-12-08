
from typing import TypedDict, Literal

from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama


class GraphState(TypedDict):
    question: str
    category: str
    answer: str


llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)


def router(state: GraphState):

    question = state["question"]

    prompt = f"""
    Classify the following question into exactly
    one category: math, it, or general.

    math: Arithmetic, algebra, calculations.
    it: Programming, computers, software, technology.
    general: History, geography, common knowledge,
    and other questions.

    Return ONLY one word:
    math, it, or general.

    Question: {question}
    """

    response = llm.invoke(prompt)

    category = response.content.strip().lower()

    # Validate the router output
    if category not in ["math", "it", "general"]:
        category = "general"

    print("Selected category:", category)

    return {"category": category}


def math_node(state: GraphState):

    response = llm.invoke(
        f"Solve this math question and explain step by step: "
        f"{state['question']}"
    )

    return {"answer": response.content}


def it_node(state: GraphState):

    response = llm.invoke(
        f"Answer this IT or technology question clearly: "
        f"{state['question']}"
    )

    return {"answer": response.content}


def general_node(state: GraphState):

    response = llm.invoke(
        f"Answer this general knowledge question: "
        f"{state['question']}"
    )

    return {"answer": response.content}


def route_question(
    state: GraphState
) -> Literal["math", "it", "general"]:

    return state["category"]


builder = StateGraph(GraphState)


builder.add_node("router", router)
builder.add_node("math_node", math_node)
builder.add_node("it_node", it_node)
builder.add_node("general_node", general_node)


builder.add_edge(START, "router")

builder.add_conditional_edges(
    "router",
    route_question,
    {
        "math": "math_node",
        "it": "it_node",
        "general": "general_node"
    }
)

builder.add_edge("math_node", END)
builder.add_edge("it_node", END)
builder.add_edge("general_node", END)


graph = builder.compile()


result = graph.invoke({
    # "question": "What is the difference between Python and Ruby?"
    # "question": "What is 125 multiplied by 8?"
    "question": "capital of france"
})


print("\nCategory:", result["category"])
print("\nAnswer:", result["answer"])


graph.get_graph().draw_mermaid_png(
    output_file_path="router_graph.png"
)

print("\nGraph diagram saved!")
