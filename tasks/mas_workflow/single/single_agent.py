from dataclasses import dataclass

from mas.agents import Agent, Env
from mas.mas import MetaMAS
from mas.memory import AgentMessage, GMemory, MASMemoryBase, MASMessage
from mas.reasoning import ReasoningBase, ReasoningConfig

from ..format import format_task_context
from .prompt import SINGLE_AGENT_SYSTEM_PROMPT, format_single_agent_prompt


@dataclass
class SingleAgent(MetaMAS):
    """A one-agent workflow backed by the existing hierarchical MAS memory.

    No memory schema is introduced here. Each decision is stored as the sole
    AgentMessage node in a StateChain state, so existing GMemory persistence,
    task retrieval, and insight generation remain unchanged.
    """

    def __post_init__(self):
        self.agent_name = "general_agent"
        self.observers = []
        self.reasoning_config = ReasoningConfig(temperature=0, stop_strs=["\n"])

    def build_system(
        self,
        reasoning: ReasoningBase,
        mas_memory: MASMemoryBase,
        env: Env,
        config: dict,
    ) -> None:
        self._successful_topk = config.get("successful_topk", 1)
        self._failed_topk = config.get("failed_topk", 1)
        self._insights_topk = config.get("insights_topk", 3)
        self._threshold = config.get("threshold", 0)
        self._use_projector = config.get("use_projector", False)
        self._max_action_retries = config.get("max_action_retries", 3)

        agent = Agent(
            name=self.agent_name,
            role="general-purpose solver",
            system_instruction=SINGLE_AGENT_SYSTEM_PROMPT,
            reasoning_module=reasoning,
        )
        self.hire([agent])
        self.set_env(env)
        self.meta_memory = mas_memory
        self._ingested_episode_keys = set()

    def schedule(self, task_config: dict) -> tuple[float, bool]:
        task_main = task_config.get("task_main")
        task_description = task_config.get("task_description")
        if task_main is None or task_description is None:
            raise ValueError("task_main and task_description are required")

        few_shots = task_config.get("few_shots", [])
        agent = self.get_agent(self.agent_name)
        self.env.reset()
        self._ingest_memory_episodes(task_config.get("memory_episodes", []))
        self.meta_memory.init_task_context(task_main, task_description)

        memory_episodes = task_config.get("memory_episodes", [])
        if memory_episodes and hasattr(self.meta_memory, "retrieve_memory_episodes"):
            memory_group = task_config.get("conversation_id") or task_config.get("id")
            successes = self.meta_memory.retrieve_memory_episodes(
                query_task=task_main,
                top_k=self._successful_topk,
                memory_group=memory_group,
            )
            failures, insights = [], []
        else:
            successes, failures, insights = self.meta_memory.retrieve_memory(
                query_task=task_main,
                successful_topk=self._successful_topk,
                failed_topk=self._failed_topk,
                insight_topk=self._insights_topk,
                threshold=self._threshold,
            )
        successful_experiences = [self._format_experience(item) for item in successes]
        failed_experiences = [self._format_experience(item) for item in failures]
        role_insights = self._project_insights(insights, agent.profile)
        self._log_retrieval(successes, failures)

        for index in range(self.env.max_trials):
            prompt = format_single_agent_prompt(
                task_description=self.meta_memory.summarize(),
                few_shots=few_shots,
                successful_experiences=successful_experiences,
                failed_experiences=failed_experiences,
                insights=role_insights,
            )
            action = self._next_action(agent, prompt)
            processed_action = self.env.process_action(action)

            self.meta_memory.add_agent_node(
                AgentMessage(
                    agent_name=agent.name,
                    system_instruction=agent.system_instruction,
                    user_instruction=prompt,
                    message=processed_action,
                ),
                upstream_agent_ids=[],
            )

            observation, reward, done = self.env.step(processed_action)
            self.meta_memory.move_memory_state(
                processed_action, observation, reward=reward
            )
            self.notify_observers(
                f"Act {index + 1}: {processed_action}\nObs {index + 1}: {observation}"
            )
            if done:
                break

        final_reward, final_done, final_feedback = self.env.feedback()
        self.notify_observers(final_feedback)
        self.meta_memory.save_task_context(label=final_done, feedback=final_feedback)
        self.meta_memory.backward(final_done)
        return final_reward, final_done

    def _next_action(self, agent: Agent, prompt: str) -> str:
        for _ in range(self._max_action_retries):
            action = agent.response(prompt, self.reasoning_config)
            if action and action.strip():
                return action
        raise RuntimeError("The agent did not produce an action")

    def _ingest_memory_episodes(self, episodes: list[dict]) -> None:
        previous_defer = getattr(self.meta_memory, "_defer_maintenance", False)
        self.meta_memory._defer_maintenance = True
        try:
            for episode in episodes:
                episode_key = episode.get("id")
                if episode_key and episode_key in self._ingested_episode_keys:
                    continue

                task_main = episode.get("task_main")
                task_description = episode.get("task_description")
                if not task_main or not task_description:
                    continue

                self.meta_memory.init_task_context(task_main, task_description)
                action = episode.get("action", "IngestConversationEpisode[]")
                observation = episode.get("observation", "Conversation episode stored.")
                self.meta_memory.add_agent_node(
                    AgentMessage(
                        agent_name="conversation_ingester",
                        system_instruction="Store the conversation episode as long-term memory.",
                        user_instruction=task_description,
                        message=observation,
                    ),
                    upstream_agent_ids=[],
                )
                self.meta_memory.move_memory_state(action, observation, reward=1)
                feedback = "Conversation episode successfully ingested."
                if hasattr(self.meta_memory, "save_memory_episode"):
                    self.meta_memory.save_memory_episode(
                        feedback=feedback,
                        memory_group=episode.get("memory_group"),
                    )
                else:
                    self.meta_memory.save_task_context(label=True, feedback=feedback)
                if episode_key:
                    self._ingested_episode_keys.add(episode_key)
        finally:
            self.meta_memory._defer_maintenance = previous_defer

    @staticmethod
    def _format_experience(message: MASMessage) -> str:
        return format_task_context(
            message.task_description,
            message.task_trajectory,
            message.get_extra_field("key_steps"),
        )

    def _project_insights(self, insights: list[str], role: str) -> list[str]:
        if self._use_projector and isinstance(self.meta_memory, GMemory):
            return self.meta_memory.project_insights(insights, role)
        return insights[:self._insights_topk]

    def _log_retrieval(self, successes: list[MASMessage], failures: list[MASMessage]) -> None:
        def preview(items: list[MASMessage]) -> str:
            if not items:
                return "(none)"
            previews = []
            for index, item in enumerate(items, 1):
                text = item.task_description.replace("\x00", "").strip()
                if len(text) > 1200:
                    text = text[:600] + "\n...[truncated]...\n" + text[-600:]
                previews.append(f"[{index}] {item.task_main.splitlines()[0]}\n{text}")
            return "\n\n".join(previews)

        self.notify_observers(
            "Retrieved successful memories:\n"
            f"{preview(successes)}\n\n"
            "Retrieved failed memories:\n"
            f"{preview(failures)}"
        )

    def add_observer(self, observer) -> None:
        self.observers.append(observer)

    def notify_observers(self, message: str) -> None:
        for observer in self.observers:
            observer.log(message)
