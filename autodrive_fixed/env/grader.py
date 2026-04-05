from driving_env import DrivingEnv


def grade(task_name: str, actions: list) -> dict:
    """
    Scoring breakdown (max 1.0):
        speed_score   -> 0.5 weight  (avg speed error vs target)
        safety_score  -> 0.5 weight  (collision = 0, near misses penalised)
    """
    env = DrivingEnv(task_name=task_name)
    env.reset()

    steps_taken  = 0
    collision    = False
    near_misses  = 0
    speed_errors = []

    ACTION_MAP = {
        "accelerate": {"acceleration":  2.0},
        "brake":      {"acceleration": -2.0},
        "maintain":   {"acceleration":  0.0},
    }

    for action in actions:
        mapped = ACTION_MAP.get(action, {"acceleration": 0.0})
        state, reward, done, info = env.step(mapped)
        steps_taken += 1

        speed_errors.append(abs(state["speed"] - state["target_speed"]))

        if info.get("safety", 1.0) == 0.0:
            collision = True
        if info.get("near_miss", False):
            near_misses += 1

        if done:
            break

    avg_error   = sum(speed_errors) / max(len(speed_errors), 1)
    speed_score = max(0.0, 1.0 - avg_error / 20.0)

    safety_score = 0.0 if collision else max(0.0, 1.0 - near_misses * 0.2)

    score = round(min(0.5 * speed_score + 0.5 * safety_score, 1.0), 2)

    return {
        "score":        score,
        "speed_score":  round(speed_score, 2),
        "safety_score": round(safety_score, 2),
        "collision":    collision,
        "near_misses":  near_misses,
        "steps_taken":  steps_taken,
    }
