long_memory_few_shots = []

long_memory_solver_system_prompt = """
Solve long-term memory question answering tasks.
The conversation history has already been chunked and stored as retrievable
memory episodes. Use the relevant successful experiences as conversation memory,
then answer the current question.

You may think briefly, but the only valid final action is:
Finish[answer]
"""
