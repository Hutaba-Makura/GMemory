import json
import os
import re
import string
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from .base_env import BaseEnv, BaseRecorder


def load_json_records(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as reader:
        if path.endswith(".jsonl"):
            return [json.loads(line) for line in reader if line.strip()]
        data = json.load(reader)
    if isinstance(data, list):
        return data
    for key in ("data", "examples", "questions", "qa"):
        if isinstance(data.get(key), list):
            return data[key]
    return []


def normalize_answer(text: Any) -> str:
    text = str(text).lower()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    if not pred_tokens or not gold_tokens:
        return float(pred_tokens == gold_tokens)
    common = set(pred_tokens) & set(gold_tokens)
    overlap = sum(min(pred_tokens.count(token), gold_tokens.count(token)) for token in common)
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def best_score(prediction: str, answers: list[str]) -> float:
    if not answers:
        return 0.0
    normalized_prediction = normalize_answer(prediction)
    scores = []
    for answer in answers:
        normalized_answer = normalize_answer(answer)
        exact = float(normalized_prediction == normalized_answer)
        contains = float(
            bool(normalized_answer)
            and (
                normalized_answer in normalized_prediction
                or normalized_prediction in normalized_answer
            )
        )
        scores.append(max(exact, contains, token_f1(prediction, answer)))
    return max(scores)


def stringify_messages(messages: Any) -> str:
    if isinstance(messages, str):
        return messages
    if isinstance(messages, dict):
        nested = (
            messages.get("messages")
            or messages.get("turns")
            or messages.get("conversation")
            or messages.get("dialogue")
            or messages.get("session")
            or messages.get("utterances")
        )
        if nested is not None:
            title = messages.get("date") or messages.get("timestamp") or messages.get("time")
            body = stringify_messages(nested)
            return f"Session date: {title}\n{body}" if title else body
        text = (
            messages.get("text")
            or messages.get("content")
            or messages.get("message")
            or messages.get("utterance")
            or messages.get("value")
        )
        if text is not None:
            speaker = (
                messages.get("speaker")
                or messages.get("role")
                or messages.get("name")
                or messages.get("author")
                or "speaker"
            )
            timestamp = messages.get("timestamp") or messages.get("time") or messages.get("date")
            prefix = f"[{timestamp}] " if timestamp else ""
            return f"{prefix}{speaker}: {text}"
        return json.dumps(messages, ensure_ascii=False)
    if isinstance(messages, list):
        lines = []
        for item in messages:
            if isinstance(item, str):
                lines.append(item)
                continue
            if not isinstance(item, dict):
                lines.append(str(item))
                continue
            nested = (
                item.get("messages")
                or item.get("turns")
                or item.get("conversation")
                or item.get("dialogue")
                or item.get("session")
                or item.get("utterances")
            )
            if nested is not None:
                title = item.get("date") or item.get("timestamp") or item.get("time")
                body = stringify_messages(nested)
                lines.append(f"Session date: {title}\n{body}" if title else body)
                continue
            speaker = (
                item.get("speaker")
                or item.get("role")
                or item.get("name")
                or item.get("author")
                or "speaker"
            )
            text = (
                item.get("text")
                or item.get("content")
                or item.get("message")
                or item.get("utterance")
                or item.get("value")
                or ""
            )
            timestamp = item.get("timestamp") or item.get("time") or item.get("date")
            prefix = f"[{timestamp}] " if timestamp else ""
            lines.append(f"{prefix}{speaker}: {text}")
        return "\n".join(lines)
    return str(messages)


def stringify_dated_sessions(sessions: Any, dates: Any = None) -> str:
    if not isinstance(sessions, list) or not isinstance(dates, list):
        return stringify_messages(sessions)
    lines = []
    for index, session in enumerate(sessions):
        date = dates[index] if index < len(dates) else None
        body = stringify_messages(session)
        lines.append(f"Session date: {date}\n{body}" if date else body)
    return "\n\n".join(lines)


def split_text_by_turns(text: str, max_turns: int, max_chars: int) -> list[str]:
    turns = [line for line in text.splitlines() if line.strip()]
    if not turns:
        return []

    chunks = []
    current = []
    current_chars = 0
    for turn in turns:
        if current and (len(current) >= max_turns or current_chars + len(turn) > max_chars):
            chunks.append("\n".join(current))
            current = []
            current_chars = 0
        current.append(turn)
        current_chars += len(turn) + 1
    if current:
        chunks.append("\n".join(current))
    return chunks


def coerce_answers(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    return [str(value)]


class LongMemoryQAEnv(BaseEnv):
    dataset_name = "long_memory"

    def __init__(self, env_config: dict[str, Any], max_trials: int = 1) -> None:
        self.env_config = env_config
        self.max_trials = max_trials
        self.score = 0.0
        self.answered = False
        self.config = {}

    def set_env(self, configs: dict) -> tuple[str, str]:
        self.config = configs
        question = configs.get("question")
        if not question:
            raise ValueError("The task config must have a question.")
        task_main = f"{self.dataset_name} question: {question}"
        task_description = (
            f"Question: {question}\n\n"
            "Use the retrieved long-term conversation memories to answer. "
            "Return exactly Finish followed by the specific answer in brackets. "
            "Do not return the literal placeholder Finish[answer]."
        )
        return task_main, task_description

    def reset(self) -> None:
        self.score = 0.0
        self.answered = False

    def step(self, action: str) -> tuple[str, float, bool]:
        action = self.process_action(action)
        answer = self._parse_finish(action)
        if answer is None:
            return "Invalid action. Use Finish followed by the specific answer in brackets.", -1, False

        self.score = best_score(answer, self.config.get("answers", []))
        self.answered = True
        return f"Answer: {answer}\nScore: {self.score:.3f}", self.score, True

    @staticmethod
    def process_action(action: str) -> str:
        action = action.strip().splitlines()[0]
        if ":" in action and not action.startswith("Finish["):
            action = action.split(":", 1)[1].strip()
        return action

    @staticmethod
    def _parse_finish(action: str) -> str | None:
        match = re.match(r"^Finish\[(.*)\]$", action, flags=re.DOTALL)
        if not match:
            return None
        return match.group(1).strip()

    def feedback(self) -> tuple[float, bool, str]:
        success = self.score > 0
        return self.score, success, f"Final score: {self.score:.3f}"


class LongMemEvalSEnv(LongMemoryQAEnv):
    dataset_name = "LongMemEval-S"


class LoCoMoEnv(LongMemoryQAEnv):
    dataset_name = "LoCoMo"


@dataclass
class LongMemoryQARecorder(BaseRecorder):
    def __post_init__(self):
        super().__post_init__()
        self.counts = 0
        self.total_score = 0.0
        self.results = []
        self.category_scores = defaultdict(list)

    def task_begin(self, task_id: int, task_config: dict):
        super().task_begin(task_id, task_config)
        sample_id = task_config.get("id", task_id)
        self.log(f"---------- Task: {task_id} ({sample_id}) ----------")
        self.log(f"Question: {task_config.get('question', '')}")
        self.log(f"Reference answers: {task_config.get('answers', [])}")

    def task_end(self, reward: float, done: bool):
        self.total_score += reward
        self.counts += 1
        average = self.total_score / self.counts
        self.log(f"score: {reward:.3f}, ave score: {average:.3f}, done: {done}")
        category = self.current_task_config.get("category") or "unknown"
        self.category_scores[str(category)].append(reward)
        self.results.append({
            "id": self.current_task_config.get("id", self.current_task_id),
            "category": category,
            "score": reward,
            "done": done,
        })

    def dataset_end(self) -> None:
        super().dataset_end()
        summary = {
            "num_examples": self.counts,
            "mean_score": self.total_score / self.counts if self.counts else 0.0,
            "by_category": {
                category: {
                    "num_examples": len(scores),
                    "mean_score": sum(scores) / len(scores),
                }
                for category, scores in sorted(self.category_scores.items())
            },
            "results": self.results,
        }
        output_path = os.path.join(self.working_dir, "summary.json")
        with open(output_path, "w", encoding="utf-8") as writer:
            json.dump(summary, writer, ensure_ascii=False, indent=2)
        self.log(f"Summary: {output_path}")


class LongMemEvalSRecorder(LongMemoryQARecorder):
    pass


class LoCoMoRecorder(LongMemoryQARecorder):
    pass


def build_memory_episodes(
    dataset_name: str,
    sample_id: str,
    conversation_text: str,
    max_turns: int = 20,
    max_chars: int = 6000,
) -> list[dict]:
    chunks = split_text_by_turns(conversation_text, max_turns=max_turns, max_chars=max_chars)
    episodes = []
    for index, chunk in enumerate(chunks):
        episode_id = f"{dataset_name}:{sample_id}:episode:{index}"
        episodes.append({
            "id": episode_id,
            "memory_group": str(sample_id),
            # G-Memory embeds task_main for retrieval. Include the source text so
            # a question retrieves semantically relevant conversation chunks.
            "task_main": (
                f"{dataset_name} conversation memory {sample_id} episode {index}\n"
                f"{chunk}"
            ),
            "task_description": (
                f"Dataset: {dataset_name}\n"
                f"Conversation id: {sample_id}\n"
                f"Episode: {index}\n\n"
                f"{chunk}"
            ),
            "action": f"IngestConversationEpisode[{episode_id}]",
            "observation": "Stored this conversation episode as long-term memory.",
        })
    return episodes


def longmemeval_s_tasks(path: str, env_config: dict | None = None) -> list[dict]:
    env_config = env_config or {}
    records = load_json_records(path)
    tasks = []
    for index, row in enumerate(records):
        sample_id = str(row.get("question_id") or row.get("id") or index)
        sessions = (
            row.get("haystack_sessions")
            or row.get("sessions")
            or row.get("conversation")
            or row.get("messages")
            or row.get("context")
            or []
        )
        conversation_text = stringify_dated_sessions(sessions, row.get("haystack_dates"))
        question = row.get("question") or row.get("query")
        if not question:
            continue
        tasks.append({
            "id": sample_id,
            "question": question,
            "answers": coerce_answers(row.get("answer") or row.get("answers")),
            "category": row.get("question_type") or row.get("category"),
            "memory_episodes": build_memory_episodes(
                "LongMemEval-S",
                sample_id,
                conversation_text,
                max_turns=env_config.get("chunk_max_turns", 20),
                max_chars=env_config.get("chunk_max_chars", 6000),
            ),
            "env_name": "longmemeval_s",
        })
    limit = env_config.get("limit")
    return tasks[:limit] if limit else tasks


def locomo_tasks(path: str, env_config: dict | None = None) -> list[dict]:
    env_config = env_config or {}
    conversations = load_json_records(path)
    tasks = []
    for conv_index, row in enumerate(conversations):
        conv_id = str(row.get("sample_id") or row.get("conversation_id") or row.get("id") or conv_index)
        conversation = row.get("conversation")
        # Official LoCoMo stores sessions in a mapping with session_1,
        # session_1_date_time, ... keys rather than a list.
        if isinstance(conversation, dict) and any(
            re.fullmatch(r"session_\d+", key) for key in conversation
        ):
            session_numbers = sorted(
                int(key.split("_")[1])
                for key in conversation
                if re.fullmatch(r"session_\d+", key)
            )
            sessions = []
            for number in session_numbers:
                session_key = f"session_{number}"
                date = conversation.get(f"{session_key}_date_time")
                sessions.append({"date": date, "turns": conversation[session_key]})
            conversation = sessions
        conversation_text = stringify_messages(
            conversation
            or row.get("messages")
            or row.get("turns")
            or row.get("dialogue")
            or row.get("session")
            or []
        )
        episodes = build_memory_episodes(
            "LoCoMo",
            conv_id,
            conversation_text,
            max_turns=env_config.get("chunk_max_turns", 20),
            max_chars=env_config.get("chunk_max_chars", 6000),
        )
        qa_items = row.get("qa") or row.get("questions") or row.get("qas") or []
        for qa_index, qa in enumerate(qa_items):
            if not isinstance(qa, dict):
                continue
            question = qa.get("question") or qa.get("query")
            if not question:
                continue
            sample_id = str(qa.get("id") or qa.get("question_id") or f"{conv_id}-{qa_index}")
            tasks.append({
                "id": sample_id,
                "conversation_id": conv_id,
                "question": question,
                "answers": coerce_answers(
                    qa.get("answer")
                    or qa.get("answers")
                    or qa.get("adversarial_answer")
                ),
                "category": qa.get("category") or qa.get("type"),
                "memory_episodes": episodes,
                "env_name": "locomo",
            })
    limit = env_config.get("limit")
    return tasks[:limit] if limit else tasks
