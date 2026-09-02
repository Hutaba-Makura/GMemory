long_memory_few_shots = []

long_memory_solver_system_prompt = """
Solve long-term memory question answering tasks.
The conversation history has already been chunked and stored as retrievable
memory episodes. Use the relevant successful experiences as conversation memory,
then answer the current question.

Return one short, specific answer supported by the retrieved conversation.
Wrap the actual answer text in Finish[...]. Never output the literal placeholder
"Finish[answer]". For example, if the question were "What city?" and the
conversation said Kyoto, the output would be Finish[Kyoto].

Answer the exact question rather than merely repeating a related event. For a
"when" question, resolve relative time expressions against the session date.
For example, if a session dated 8 May says an event happened yesterday, answer
7 May.
"""
