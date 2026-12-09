
# Day 4 - Memory Enabled LangGraph Agent

## 1. Project Overview

This project implements a memory-enabled conversational
agent using LangGraph and a locally running Ollama LLM.

Model: Qwen 2.5 3B
Runtime: Ollama
Framework: LangGraph
Language: Python

The agent supports two types of memory:

1. Short-term memory (thread-level memory)
2. Long-term memory (user-level memory across threads)

The purpose is to maintain conversation context and
remember important user information across separate
conversations.

---

## 2. Graph Sketch

START
  |
  v
load_memory
  |
  v
call_llm
  |
  v
save_memory
  |
  v
END

### Node Responsibilities

- load_memory:
  Retrieves saved user information from the long-term
  memory store.

- call_llm:
  Sends the conversation history and retrieved memories
  to the Qwen 2.5 3B model through Ollama.

- save_memory:
  Checks whether the user explicitly requested to
  remember something and saves that information.

---

## 3. Memory Architecture

### A. Short-Term Memory

Implementation: InMemorySaver

Purpose:
- Maintain conversation history.
- Remember previous messages in the same conversation.
- Restore conversation state when the same thread resumes.

Identification:
- thread_id

Example:

Thread 1:
User: My name is Ishika.
User: What is my name?
Agent: Your name is Ishika.

Thread 2:
A separate conversation with independent chat history.

### B. Long-Term Memory

Implementation: InMemoryStore

Purpose:
- Store important user information.
- Retrieve previously saved information.
- Share user memories across different threads.

Namespace:

("users", user_id)

Example:

Thread 1:
User: Remember that my name is Ishika.

The agent saves this fact in the long-term store.

Thread 2:
User: What is my name?

The agent retrieves the saved information and responds:
Your name is Ishika.

---

## 4. State Fields

The agent uses a TypedDict-based state extending
LangGraph's MessagesState.

| Field | Type | Description |
|---|---|---|
| messages | list | Conversation messages |
| user_id | str | Identifies the user |
| memories | list[str] | Retrieved long-term memories |

### Context

| Field | Type | Description |
|---|---|---|
| user_id | str | Identifies whose memories to access |

The messages field is managed using LangGraph's
message state reducer.

---

## 5. Nodes

### Node 1: load_memory

Input:
- user_id

Operation:
- Reads the user's namespace from InMemoryStore.
- Retrieves previously saved facts.

Output:
- memories

### Node 2: call_llm

Input:
- Conversation messages
- Retrieved long-term memories

Operation:
- Creates a system prompt containing relevant memories.
- Sends the prompt and conversation history to Ollama.
- Uses Qwen 2.5 3B to generate the response.

Output:
- Assistant response

### Node 3: save_memory

Input:
- Latest user message
- user_id

Operation:
- Checks for the "Remember that" instruction.
- Extracts the requested fact.
- Saves it in the long-term store.

Output:
- Updated long-term memory store.

---

## 6. Tools

### save_memory_tool

Purpose:
Saves a user fact in long-term memory.

Implementation:
InMemoryStore.put()

### search_memory_tool

Purpose:
Retrieves previously stored user facts.

Implementation:
InMemoryStore.search()

These are Python helper tools called by graph nodes.

---

## 7. Persistence Configuration

Short-term memory:

InMemorySaver()

Long-term memory:

InMemoryStore()

Both are configured during graph compilation.

graph = builder.compile(
    checkpointer=checkpointer,
    store=store
)

The graph uses thread_id for conversation-level
memory and user_id for cross-thread memory.

Note:
Both implementations are in-memory and are intended
for learning and testing. Data is lost when the
Python process is restarted.

---

## 8. Test Data

Test User:
user_id = "ishika"

### Test Case 1: Save Long-Term Memory

Thread ID: thread_1

Input:
Remember that my name is Ishika.

Expected:
The agent saves the fact in InMemoryStore.

### Test Case 2: Retrieve Memory in Same Thread

Thread ID: thread_1

Input:
What is my name?

Expected:
The agent responds that the user's name is Ishika.

### Test Case 3: Retrieve Memory Across Threads

Thread ID: thread_2

Input:
What is my name?

Expected:
The agent retrieves the same saved fact using
the user_id, even though the thread_id is different.

### Test Case 4: Thread Isolation

Use another thread_id with the same user_id.

Expected:
The new thread does not inherit the previous
thread's conversation history, but can access
the user's long-term memories.

---

## 9. Execution

Run:

python memory_graph.py

The application demonstrates:

- Conversation continuity within a thread.
- Separate conversation histories across threads.
- Saving user information.
- Retrieving long-term memories across threads.
- Local LLM execution through Ollama.

---

## 10. Future Improvements

- Add automatic memory extraction.
- Add memory update and deletion.
- Introduce persistent database-backed storage.
- Add semantic memory retrieval using embeddings.
- Add memory validation and duplicate detection.
