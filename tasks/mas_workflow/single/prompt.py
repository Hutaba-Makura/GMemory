SINGLE_AGENT_SYSTEM_PROMPT = """You are a general-purpose autonomous agent.
Solve the task by interacting with the provided environment. At each turn, output
exactly one action accepted by the environment. Use observations, relevant past
experiences, and general insights to decide the next action. Do not invent an
observation or claim that an action succeeded before the environment confirms it.
"""


def format_single_agent_prompt(
    task_description: str,
    few_shots: list[str],
    successful_experiences: list[str],
    failed_experiences: list[str],
    insights: list[str],
) -> str:
    """Build a prompt while keeping the three kinds of retrieved memory distinct."""

    def section(title: str, items: list[str]) -> str:
        body = "\n\n".join(items) if items else "(none)"
        return f"## {title}\n{body}"

    return "\n\n".join([
        section("Task examples", few_shots),
        section("Relevant successful experiences", successful_experiences),
        section("Relevant failed experiences (avoid repeating these mistakes)", failed_experiences),
        section("Generalized insights", [f"{i}. {item}" for i, item in enumerate(insights, 1)]),
        f"## Current task and trajectory\n{task_description}",
        "Return exactly one next action.",
    ])
