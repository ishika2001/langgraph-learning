1. Short-Term Memory Testing

Objective: Verify that conversation history is remembered within the same thread but not across different threads.
Command / Input	Expected output
python day-4/memory_graph.py	Application starts successfully.
Enter User ID: test_user	User ID is set.
Enter Thread ID: short_1	Thread ID is set.
/mode short	Short-term memory activated.
My name is Kavita.	Agent acknowledges the message.
I work as a Backend Developer.	Agent acknowledges the message.
What is my name and profession?	Agent recalls Kavita and Backend Developer.
/thread short_2	Thread switches to short_2.
What is my name and profession?	Agent should not know these details from the previous thread.

If testing breaks:
- Agent forgets details in short_1: Check whether InMemorySaver is configured as the graph checkpointer.
- Agent remembers details in short_2: Check whether the thread ID is actually changing in the graph configuration.
- Agent gives incorrect details: Check the messages passed to the LLM and its system prompt; the model may hallucinate.
2. Long-Term Memory Testing
Objective: Verify that user information is stored and retrieved across different threads using InMemoryStore.
Command / Input	Expected output
/mode long	Long-term memory activated.
/thread long_1	Thread switches to long_1.
My name is Ananya.	Agent processes and stores the name.
I work as a Python Developer.	Agent processes and stores the profession.
/memories	Displays saved facts: Ananya and Python Developer.
/thread long_2	Thread switches to long_2.
What is my name and profession?	Agent recalls Ananya and Python Developer.
/user rahul	User switches to rahul.
/thread rahul_1	New thread starts for Rahul.
What is my name?	Agent should not retrieve Ananya's information.

If testing breaks:
- /memories shows no saved facts: Check the save_memory node, fact extraction logic, and InMemoryStore write operation.
- Agent cannot recall facts in long_2: Check the load_memory node, user namespace, and whether memory_mode is set to long.
- Rahul can retrieve Ananya's information: Check whether the store namespace uses the current user_id.
- Facts disappear after restarting: Expected behaviour. InMemoryStore and InMemorySaver are volatile and do not persist data across application restarts.