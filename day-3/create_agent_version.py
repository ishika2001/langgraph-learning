
from langchain.agents import create_agent
from langchain_ollama import ChatOllama

from tool_agent import tools

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)

agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=(
        
        "You are a helpful assistant. "
        "Use the calculator tool for mathematical calculations. "
        "Use the get_current_time tool when asked about current time. "
        "For other questions, answer directly."
    )
)


while True:

    question = input("\nYou: ")

    if question.lower() in ["exit", "quit"]:
        break

    result = agent.invoke({
        "messages": [
            {"role": "user", "content": question}
        ]
    })

    print("\nAgent:", result["messages"][-1].content)
