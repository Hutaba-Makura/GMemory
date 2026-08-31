import os
import sys
import types
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# The workflow imports the project's optional API/vector-store dependencies.
# This smoke test replaces only those unavailable dependencies; it never calls
# an API, downloads a model, or calculates a benchmark score.
os.environ.setdefault("OPENAI_API_BASE", "http://localhost/v1")
os.environ.setdefault("OPENAI_API_KEY", "test-only")


def install_stub(module_name: str, **attributes) -> None:
    module = types.ModuleType(module_name)
    for name, value in attributes.items():
        setattr(module, name, value)
    sys.modules[module_name] = module


class Placeholder:
    pass


install_stub("openai", OpenAI=Placeholder)
install_stub("sentence_transformers", SentenceTransformer=Placeholder)
install_stub("langchain_chroma", Chroma=Placeholder)
install_stub("langchain")
install_stub("langchain.docstore")
install_stub("langchain.docstore.document", Document=Placeholder)
install_stub("finch", FINCH=Placeholder)

from mas.memory.common import MASMessage
from tasks.mas_workflow import get_mas


class FakeReasoning:
    def __call__(self, prompts, config):
        prompt = prompts[1].content
        assert "Relevant successful experiences" in prompt
        assert "Relevant failed experiences" in prompt
        assert "Generalized insights" in prompt
        return "Finish[done]"


class FakeEnv:
    max_trials = 2

    def __init__(self):
        self.actions = []

    def reset(self):
        self.actions.clear()

    @staticmethod
    def process_action(action):
        return action.strip()

    def step(self, action):
        self.actions.append(action)
        return "completed", 1, True

    def feedback(self):
        return 1, True, "success"


class FakeMemory:
    def __init__(self):
        self.context = None
        self.calls = []

    def init_task_context(self, task, description):
        self.context = MASMessage(task, description)

    def retrieve_memory(self, **kwargs):
        self.calls.append(("retrieve", kwargs))
        success = MASMessage("old success", "successful approach", "Finish[done]", True)
        failure = MASMessage("old failure", "failed approach", "BadAction[]", False)
        return [success], [failure], ["Use the observed evidence"]

    def summarize(self):
        return self.context.task_description + self.context.task_trajectory

    def add_agent_node(self, message, upstream_agent_ids):
        self.calls.append(("node", message.agent_name, message.message, upstream_agent_ids))
        return "general_agent-0"

    def move_memory_state(self, action, observation, **kwargs):
        self.calls.append(("state", action, observation, kwargs))
        self.context.move_state(action, observation, **kwargs)

    def save_task_context(self, label, feedback=None):
        self.calls.append(("save", label, feedback))

    def backward(self, reward):
        self.calls.append(("backward", reward))


class SingleAgentSmokeTest(unittest.TestCase):
    def test_one_complete_task(self):
        workflow = get_mas("single")
        env = FakeEnv()
        memory = FakeMemory()
        workflow.build_system(
            FakeReasoning(),
            memory,
            env,
            {"successful_topk": 1, "failed_topk": 1, "insights_topk": 1},
        )

        result = workflow.schedule({
            "task_main": "demo task",
            "task_description": "Complete the demo",
            "few_shots": [],
        })

        self.assertEqual((1, True), result)
        self.assertEqual(["Finish[done]"], env.actions)
        self.assertEqual(
            ["retrieve", "node", "state", "save", "backward"],
            [call[0] for call in memory.calls],
        )
        self.assertEqual(("general_agent", "Finish[done]", []), memory.calls[1][1:])
        self.assertEqual(
            ("Finish[done]", "completed", {"reward": 1}),
            memory.calls[2][1:],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
