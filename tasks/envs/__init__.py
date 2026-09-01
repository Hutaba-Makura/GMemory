import json
import os
import jsonlines

from .base_env import BaseEnv, BaseRecorder
from .alfworld_env import AlfworldEnv, AlfworldRecorder, get_env_name_from_gamefile, prefixes
from .sciworld_env import SciworldEnv, SciworldRecorder, build_simplification_str
from .fever_env import FeverEnv, FeverRecorder
from .pddl_env.pddl_env import PDDLEnv, PDDLRecorder, get_all_environment_configs
from .long_memory_env import (
    LongMemEvalSEnv,
    LongMemEvalSRecorder,
    LoCoMoEnv,
    LoCoMoRecorder,
    locomo_tasks,
    longmemeval_s_tasks,
)

TASKS_PATH = {
    'alfworld': 'data/alfworld/alfworld_tasks_suffix.json',
    'fever': 'data/fever/fever_dev.jsonl',
    'pddl': 'data/pddl/test.jsonl',
    'sciworld': 'data/sciworld/test.jsonl',
    'longmemeval_s': 'data/longmemeval/longmemeval_s_cleaned.json',
    'locomo': 'data/locomo/locomo10.json',
}

## Tasks
alfworld_tasks: list[dict] = [
    {
        'task': f'{row["goal"]}',
        'env_kwargs': {
            'config': 'alfworld',
            "gamefile": row["gamefile"],
        },
        'task_type': prefixes[get_env_name_from_gamefile(row["gamefile"])],
        'env_name': get_env_name_from_gamefile(row["gamefile"])
    } for row in json.load(open(TASKS_PATH['alfworld'], "r")) 
]

sciworld_tasks: list = []
with open(TASKS_PATH['sciworld'], 'r+', encoding='utf-8') as f:
    for item in jsonlines.Reader(f):
        task_name = item["additional_info"]["env_name"]
        var = item["additional_info"]["var"]
        sciworld_tasks.append({
            "id": item['id'],
            "task_name": task_name,
            "var": var,
            "modified_goal": item["goal"],
            "subgoals": item['subgoals'],
            "difficulty": item["difficulty"],
            "simplification_str": build_simplification_str()
        })

with open(TASKS_PATH['fever'], 'r') as f:
    fever_tasks = [
        {
            'task': row['claim'],
            'answer': row['label'],
            'env_name': 'fever',
        }
        for row in (json.loads(line) for line in f) 
    ][:100]


TASK_NAMES = ["barman", "blockworld", "gripper", "tyreworld"]
pddl_tasks: list[dict] = get_all_environment_configs(TASK_NAMES, TASKS_PATH['pddl'])

longmemeval_s_env_config = {}
locomo_env_config = {}
if os.path.exists('tasks/env_configs/longmemeval_s_config.yaml'):
    import yaml
    with open('tasks/env_configs/longmemeval_s_config.yaml') as reader:
        longmemeval_s_env_config = yaml.safe_load(reader) or {}
if os.path.exists('tasks/env_configs/locomo_config.yaml'):
    import yaml
    with open('tasks/env_configs/locomo_config.yaml') as reader:
        locomo_env_config = yaml.safe_load(reader) or {}

longmemeval_s_task_data = longmemeval_s_tasks(
    TASKS_PATH['longmemeval_s'],
    longmemeval_s_env_config,
)
locomo_task_data = locomo_tasks(
    TASKS_PATH['locomo'],
    locomo_env_config,
)


TASK_DATA = {
    'alfworld': alfworld_tasks,
    'sciworld': sciworld_tasks,
    'fever': fever_tasks,
    'pddl': pddl_tasks,
    'longmemeval_s': longmemeval_s_task_data,
    'locomo': locomo_task_data,
}

ENVS = {
    'alfworld': AlfworldEnv,
    'sciworld': SciworldEnv,
    'fever': FeverEnv,
    'pddl': PDDLEnv,
    'longmemeval_s': LongMemEvalSEnv,
    'locomo': LoCoMoEnv,
}

RECORDERS = {
    'alfworld': AlfworldRecorder,
    'sciworld': SciworldRecorder,
    'fever': FeverRecorder,
    'pddl': PDDLRecorder,
    'longmemeval_s': LongMemEvalSRecorder,
    'locomo': LoCoMoRecorder,
}


def get_env(task: str, env_config: dict, max_trials: int) -> BaseEnv:
    
    if ENVS.get(task) is None:
        raise ValueError(f'Unsupported task type: {task}')
    
    return ENVS.get(task)(env_config, max_trials)

def get_recorder(task: str, working_dir: str, namespace: str) -> BaseRecorder:
    
    if RECORDERS.get(task) is None:
        raise ValueError(f'Unsupported task type: {task}')
    
    return RECORDERS.get(task)(working_dir=working_dir, namespace=namespace)

def get_task(task: str) -> list[dict]:

    if TASK_DATA.get(task) is None:
        raise ValueError(f'Unsupported task type: {task}')
    
    return TASK_DATA.get(task)
