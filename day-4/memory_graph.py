
"""
Day 4 - Interactive LangGraph Memory Agent

Short-term memory: InMemorySaver
Long-term memory: InMemoryStore
LLM: Ollama Qwen 2.5 3B

Console commands:
    /user <id>
    /thread <id>
    /mode short
    /mode long
    /memories
    /exit
"""

import re

from typing import TypedDict

from langchain_ollama import ChatOllama
from langchain_core.messages import (
    HumanMessage,
    SystemMessage
)

from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langgraph.runtime import Runtime


# ==================================================
# 1. MODEL CONFIGURATION
# ==================================================

llm = ChatOllama(
    model="qwen2.5:3b",
    temperature=0
)


# ==================================================
# 2. CONTEXT
# ==================================================

class Context(TypedDict):
    user_id: str
    memory_mode: str


# ==================================================
# 3. GRAPH STATE
# ==================================================

class AgentState(MessagesState):
    memories: list[str]


# ==================================================
# 4. MEMORY EXTRACTION
# ==================================================

def extract_facts(message: str):

    patterns = {
        "name": r"\bmy name is\s+(.+)",
        "profession": r"\bI work as\s+(.+)",
        "favorite_language": r"\bmy favorite language is\s+(.+)",
        "location": r"\bI live in\s+(.+)"
    }

    facts = {}

    for key, pattern in patterns.items():

        match = re.search(pattern, message, re.IGNORECASE)

        if match:
            value = match.group(1).strip().rstrip(".")

            facts[key] = value

    return facts


# ==================================================
# 5. LONG-TERM MEMORY FUNCTIONS
# ==================================================

def save_memory_tool(store, user_id, facts):

    namespace = ("users", user_id)

    for key, value in facts.items():

        store.put(
            namespace,
            key,
            {
                "text": f"{key.replace('_', ' ')}: {value}"
            }
        )

        print(f"[SAVED] {key}: {value}")


def search_memory_tool(store, user_id):

    namespace = ("users", user_id)

    results = store.search(
        namespace,
        limit=50
    )

    return [
        item.value["text"]
        for item in results
    ]


# ==================================================
# 6. NODE 1 - LOAD MEMORY
# ==================================================

def load_memory(state: AgentState, runtime: Runtime[Context]):

    user_id = runtime.context["user_id"]
    mode = runtime.context["memory_mode"]

    # Short mode does not retrieve long-term memories
    if mode == "short":
        memories = []

    else:
        memories = search_memory_tool(
            runtime.store,
            user_id
        )

    print("\n[LOAD MEMORY]")
    print("User ID:", user_id)
    print("Retrieved:", memories)

    return {
        "memories": memories
    }


# ==================================================
# 7. NODE 2 - CALL LLM
# ==================================================

def call_llm(state: AgentState):

    memories = state.get("memories", [])

    memory_context = "\n".join(
        f"- {memory}" for memory in memories
    )

    system_prompt = f"""
    You are a friendly personal assistant.

    You can use the following saved user information:

    {memory_context}

    Instructions:

    1. Use previous conversation messages to understand context.
    2. Use saved information when relevant.
    3. Never invent personal information.
    4. If you don't know something, say so.
    5. Respond naturally and concisely.
    """

    messages = [
        SystemMessage(content=system_prompt),
        *state["messages"]
    ]

    response = llm.invoke(messages)

    return {
        "messages": [response]
    }


# ==================================================
# 8. NODE 3 - SAVE MEMORY
# ==================================================

def save_memory(state: AgentState, runtime: Runtime[Context]):

    user_id = runtime.context["user_id"]
    mode = runtime.context["memory_mode"]

    # Only long mode saves permanent user facts
    if mode != "long":
        return {}

    last_message = next(
        (
            message
            for message in reversed(state["messages"])
            if isinstance(message, HumanMessage)
        ),
        None
    )

    if not last_message:
        return {}

    facts = extract_facts(last_message.content)

    if facts:

        save_memory_tool(
            runtime.store,
            user_id,
            facts
        )

    return {}


# ==================================================
# 9. BUILD GRAPH
# ==================================================

builder = StateGraph(
    AgentState,
    context_schema=Context
)

builder.add_node("load_memory", load_memory)
builder.add_node("call_llm", call_llm)
builder.add_node("save_memory", save_memory)

builder.add_edge(START, "load_memory")
builder.add_edge("load_memory", "call_llm")
builder.add_edge("call_llm", "save_memory")
builder.add_edge("save_memory", END)


# ==================================================
# 10. MEMORY CONFIGURATION
# ==================================================

checkpointer = InMemorySaver()

store = InMemoryStore()

graph = builder.compile(
    checkpointer=checkpointer,
    store=store
)


# ==================================================
# 11. CHAT FUNCTION
# ==================================================

def chat(user_input, user_id, thread_id, mode):

    config = {
        "configurable": {
            # Separate conversation history for each user/thread
            "thread_id": f"{user_id}:{thread_id}"
        }
    }

    result = graph.invoke(
        {
            "messages": [
                HumanMessage(content=user_input)
            ]
        },
        config=config,
        context={
            "user_id": user_id,
            "memory_mode": mode
        }
    )

    print("\nAgent:", result["messages"][-1].content)



# ==================================================
# 12. INTERACTIVE CONSOLE
# ==================================================

if __name__ == "__main__":

    current_user = input("Enter User ID [ishika]: ").strip() or "ishika"
    current_thread = input("Enter Thread ID [session_1]: ").strip() or "session_1"
    current_mode = "long"

    print("\n====================================")
    print("       LANGGRAPH MEMORY AGENT")
    print("====================================")

    print("Model: Ollama Qwen 2.5 3B")
    print("User ID:", current_user)
    print("Thread ID:", current_thread)
    print("Memory Mode:", current_mode)

    print("""
Commands:
    /user <user_id>
    /thread <thread_id>
    /mode short
    /mode long
    /memories
    /exit
    """)

    while True:

        print("\n------------------------------------")
        print("User ID   :", current_user)
        print("Thread ID :", current_thread)
        print("Memory    :", current_mode)

        try:
            user_input = input("\nYou: ").strip()

        except (KeyboardInterrupt, EOFError):
            print("\nExiting agent...")
            break

        if not user_input:
            continue

        if user_input == "/exit":
            print("Goodbye!")
            break

        elif user_input.startswith("/user "):
            current_user = user_input.split(" ", 1)[1].strip()
            print("Switched user:", current_user)
            continue

        elif user_input.startswith("/thread "):
            current_thread = user_input.split(" ", 1)[1].strip()
            print("Switched thread:", current_thread)
            continue

        elif user_input == "/mode short":
            current_mode = "short"
            print("Short-term memory activated.")
            continue

        elif user_input == "/mode long":
            current_mode = "long"
            print("Long-term memory activated.")
            continue

        elif user_input == "/memories":

            memories = search_memory_tool(store, current_user)

            print("\nSaved memories:")

            if memories:
                for memory in memories:
                    print("-", memory)
            else:
                print("No memories found.")

            continue

        chat(
            user_input,
            current_user,
            current_thread,
            current_mode
        )
