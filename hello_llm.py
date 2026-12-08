
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from langchain_ollama import ChatOllama


# 1. Define the state
class GraphState(TypedDict):
    question: str
    cleaned_question: str
    answer: str


# 2. Connect Ollama
llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)


# 3. First node: Clean the question
def clean_question(state: GraphState):

    question = state["question"]

    cleaned = question.strip()

    print("Cleaning question:", cleaned)

    return {
        "cleaned_question": cleaned
    }


# 4. Second node: Ask the LLM
def ask_llm(state: GraphState):

    question = state["cleaned_question"]

    response = llm.invoke(question)

    return {
        "answer": response.content
    }


# 5. Create the graph
builder = StateGraph(GraphState)


# 6. Add nodes
builder.add_node("clean_question", clean_question)
builder.add_node("ask_llm", ask_llm)


# 7. Connect nodes
builder.add_edge(START, "clean_question")
builder.add_edge("clean_question", "ask_llm")
builder.add_edge("ask_llm", END)


# 8. Compile the graph
graph = builder.compile()


# 9. Execute the graph
result = graph.invoke({
    "question": "   Explain LangGraph with an example.   "
})


# 10. Print the result
print("\nFinal Answer:")
print(result["answer"])


# 11. Generate graph diagram
graph.get_graph().draw_mermaid_png(
    output_file_path="first_graph.png"
)

print("\nGraph diagram saved!")
