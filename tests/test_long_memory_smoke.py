import json
import os
import sys
import types
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("OPENAI_API_BASE", "http://localhost/v1")
os.environ.setdefault("OPENAI_API_KEY", "test-only")
os.environ.setdefault("ALFWORLD_DATA", str(PROJECT_ROOT / ".alfworld-data"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".matplotlib-cache"))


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
from tasks.envs.long_memory_env import LongMemEvalSEnv, locomo_tasks, longmemeval_s_tasks
from tasks.mas_workflow import get_mas


class LongMemoryReasoning:
    def __call__(self, prompts, config):
        prompt = prompts[1].content
        assert "Relevant successful experiences" in prompt
        assert "jasmine tea" in prompt
        assert "Generalized insights" in prompt
        assert "Use retrieved conversation evidence." in prompt
        assert "Question: What tea does Maya prefer?" in prompt
        return "Finish[jasmine tea]"


class RecordingMemory:
    def __init__(self):
        self.context = None
        self.saved = []
        self.calls = []

    def init_task_context(self, task, description):
        self.context = MASMessage(task, description)
        self.calls.append(("init", task))

    def retrieve_memory(self, **kwargs):
        self.calls.append(("retrieve", kwargs))
        return list(self.saved), [], ["Use retrieved conversation evidence."]

    def summarize(self):
        return self.context.task_description + self.context.task_trajectory

    def add_agent_node(self, message, upstream_agent_ids):
        self.calls.append(("node", message.agent_name, message.message, upstream_agent_ids))
        self.context.add_message_to_current_state(message, upstream_agent_ids)
        return "node-0"

    def move_memory_state(self, action, observation, **kwargs):
        self.calls.append(("state", action, observation, kwargs))
        self.context.move_state(action, observation, **kwargs)

    def save_task_context(self, label, feedback=None):
        self.calls.append(("save", label, feedback))
        self.context.label = label
        if label and self.context.task_main.startswith("LongMemEval-S conversation memory"):
            self.saved.append(self.context)

    def backward(self, reward):
        self.calls.append(("backward", reward))


def test_longmemeval_s_loader_builds_chunked_memory_episodes(tmp_path):
    dataset_path = tmp_path / "longmemeval_s_cleaned.json"
    dataset_path.write_text(
        json.dumps([
            {
                "question_id": "q-1",
                "question_type": "single-session-user",
                "question": "What tea does Maya prefer?",
                "answer": "jasmine tea",
                "haystack_dates": ["2024-01-01", "2024-01-08"],
                "haystack_sessions": [
                    [
                        {"role": "user", "content": "Maya likes jasmine tea."},
                        {"role": "assistant", "content": "Noted."},
                    ],
                    [
                        {"role": "user", "content": "She avoids coffee."},
                        {"role": "assistant", "content": "Understood."},
                    ],
                ],
            }
        ]),
        encoding="utf-8",
    )

    tasks = longmemeval_s_tasks(
        str(dataset_path),
        {"chunk_max_turns": 2, "chunk_max_chars": 1000},
    )

    assert len(tasks) == 1
    assert tasks[0]["id"] == "q-1"
    assert tasks[0]["answers"] == ["jasmine tea"]
    assert len(tasks[0]["memory_episodes"]) > 1
    episode_text = "\n".join(item["task_description"] for item in tasks[0]["memory_episodes"])
    assert "Session date: 2024-01-01" in episode_text
    assert "Maya likes jasmine tea." in episode_text
    assert "Maya likes jasmine tea." in tasks[0]["memory_episodes"][0]["task_main"]


def test_locomo_loader_builds_qa_tasks_with_shared_memory_episodes(tmp_path):
    dataset_path = tmp_path / "locomo10.json"
    dataset_path.write_text(
        json.dumps([
            {
                "sample_id": "conv-1",
                "conversation": [
                    {
                        "date": "2024-02-01",
                        "turns": [
                            {"speaker": "A", "text": "I moved to Kyoto."},
                            {"speaker": "B", "text": "Kyoto sounds lovely."},
                        ],
                    }
                ],
                "qa": [
                    {"question": "Where did A move?", "answer": "Kyoto", "category": "single-hop"},
                    {
                        "question": "Where did A not move?",
                        "adversarial_answer": "Osaka",
                        "category": "adversarial",
                    },
                ],
            }
        ]),
        encoding="utf-8",
    )

    tasks = locomo_tasks(str(dataset_path), {"chunk_max_turns": 2, "chunk_max_chars": 1000})

    assert len(tasks) == 2
    assert tasks[0]["conversation_id"] == "conv-1"
    assert tasks[0]["answers"] == ["Kyoto"]
    assert tasks[1]["answers"] == ["Osaka"]
    assert tasks[0]["memory_episodes"] == tasks[1]["memory_episodes"]
    assert "I moved to Kyoto." in tasks[0]["memory_episodes"][0]["task_description"]


def test_locomo_loader_supports_official_session_mapping(tmp_path):
    dataset_path = tmp_path / "locomo10.json"
    dataset_path.write_text(
        json.dumps([{
            "sample_id": "conv-official",
            "conversation": {
                "speaker_a": "Caroline",
                "speaker_b": "Melanie",
                "session_1_date_time": "1:56 pm on 8 May, 2023",
                "session_1": [
                    {"speaker": "Caroline", "text": "I adopted a dog."},
                    {"speaker": "Melanie", "text": "That is wonderful."},
                ],
            },
            "qa": [{"question": "What did Caroline adopt?", "answer": "a dog"}],
        }]),
        encoding="utf-8",
    )

    tasks = locomo_tasks(str(dataset_path), {"chunk_max_turns": 20, "chunk_max_chars": 1000})
    episode = tasks[0]["memory_episodes"][0]["task_description"]
    assert "Session date: 1:56 pm on 8 May, 2023" in episode
    assert "Caroline: I adopted a dog." in episode


def test_single_agent_ingests_longmemeval_memory_before_answering():
    env = LongMemEvalSEnv({}, max_trials=1)
    task_config = {
        "question": "What tea does Maya prefer?",
        "answers": ["jasmine tea"],
        "memory_episodes": [
            {
                "id": "LongMemEval-S:q-1:episode:0",
                "task_main": "LongMemEval-S conversation memory q-1 episode 0",
                "task_description": "Maya told the assistant that she prefers jasmine tea.",
                "action": "IngestConversationEpisode[LongMemEval-S:q-1:episode:0]",
                "observation": "Stored this conversation episode as long-term memory.",
            }
        ],
    }
    task_main, task_description = env.set_env(task_config)
    task_config.update(task_main=task_main, task_description=task_description, few_shots=[])

    workflow = get_mas("single")
    memory = RecordingMemory()
    workflow.build_system(
        LongMemoryReasoning(),
        memory,
        env,
        {"successful_topk": 1, "failed_topk": 0, "insights_topk": 3},
    )

    assert workflow.schedule(task_config) == (1.0, True)
    assert [call[0] for call in memory.calls].count("retrieve") == 1
    retrieve_call = next(call for call in memory.calls if call[0] == "retrieve")
    assert retrieve_call[1]["insight_topk"] == 3
    assert memory.calls[0] == ("init", "LongMemEval-S conversation memory q-1 episode 0")
    assert any(call[0] == "state" and "IngestConversationEpisode" in call[1] for call in memory.calls)
