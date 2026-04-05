TASKS = {
    "easy": {
        "name":         "easy",
        "description":  "Straight road, maintain target speed",
        "target_speed": 20,
        "max_steps":    50,
        "obstacles":    False,
        "pedestrians":  False,
    },
    "medium": {
        "name":         "medium",
        "description":  "Road with obstacles, maintain safe following distance",
        "target_speed": 20,
        "max_steps":    75,
        "obstacles":    True,
        "pedestrians":  False,
    },
    "hard": {
        "name":         "hard",
        "description":  "Emergency braking, pedestrians, tight step limit",
        "target_speed": 25,
        "max_steps":    100,
        "obstacles":    True,
        "pedestrians":  True,
    },
}


def get_task(task_name: str) -> dict:
    if task_name not in TASKS:
        raise ValueError(f"Unknown task: '{task_name}'. Choose from: {list(TASKS.keys())}")
    return TASKS[task_name]


def list_tasks() -> list:
    return list(TASKS.keys())
