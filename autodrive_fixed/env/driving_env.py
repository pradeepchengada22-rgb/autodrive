import random
from typing import Literal
from pydantic import BaseModel
from tasks import get_task


class DrivingObservation(BaseModel):
    speed:        float
    target_speed: float
    distance:     float
    ttc:          float


class DrivingAction(BaseModel):
    action: Literal["accelerate", "brake", "maintain"]


class DrivingReward(BaseModel):
    value:   float
    done:    bool
    success: bool


class DrivingEnv:
    """
    AutoDrive RL Environment

    Actions:
        accelerate  -> +2 speed
        brake       -> -2 speed
        maintain    -> no change

    State:
        speed, target_speed, distance, ttc

    Critical events:
        high_speed_collision, extreme_overspeed, pedestrian_violation
        -> immediate -200 reward, episode ends
    """

    VALID_ACTIONS = ["accelerate", "brake", "maintain"]
    ACTION_MAP    = {"accelerate": 2.0, "brake": -2.0, "maintain": 0.0}

    MAX_SPEED          = 30
    MAX_ERROR          = 20
    SMOOTH_THRESHOLD   = 10
    OVERSPEED_WEIGHT   = 2
    EVENT_WEIGHT       = 5
    TTC_THRESHOLD      = 2.0
    HIGH_SPEED_THRESH  = 25

    def __init__(self, task_name: str = "easy"):
        self.task      = get_task(task_name)
        self.task_name = task_name
        self.reset()

    def reset(self) -> dict:
        self.speed         = 0.0
        self.prev_speed    = 0.0
        self.target_speed  = float(self.task.get("target_speed", random.uniform(10, 25)))
        self.distance      = 100.0
        self.total_distance= 100.0
        self.ttc           = 10.0
        self.done          = False

        self.total_step_reward  = 0.0
        self.total_event_reward = 0.0
        self.near_miss_count    = 0
        self.collision          = False
        self.off_road           = False
        self.total_speed_error  = 0.0
        self.steps              = 0
        self.successful_events  = 0
        self.total_events       = 0

        return self.state()

    def state(self) -> dict:
        return {
            "speed":        round(self.speed, 2),
            "target_speed": round(self.target_speed, 2),
            "distance":     round(self.distance, 2),
            "ttc":          round(self.ttc, 2),
        }

    def step(self, action):
        if self.done:
            return self.state(), 0.0, True, {"message": "Episode already finished."}

        if isinstance(action, str):
            if action not in self.VALID_ACTIONS:
                return self.state(), -0.5, False, {"message": f"Invalid action: {action}"}
            acc = self.ACTION_MAP[action]
        else:
            acc = action.get("acceleration", 0.0)

        info = {}

        self.prev_speed  = self.speed
        self.speed       = max(0.0, self.speed + acc)
        self.distance    = max(0.0, self.distance - self.speed * 0.1)
        self.ttc         = self.distance / max(self.speed, 0.1)

        # Critical events
        critical_event = None

        if self.distance <= 0:
            self.collision = True

        if self.collision and self.speed > self.HIGH_SPEED_THRESH:
            critical_event = "high_speed_collision"

        if self.speed > self.MAX_SPEED * 1.5:
            critical_event = "extreme_overspeed"

        use_pedestrians = self.task.get("pedestrians", False)
        if use_pedestrians and random.random() < 0.05:
            self.total_events += 1
            if self.speed < 5:
                self.successful_events += 1
            else:
                critical_event = "pedestrian_violation"

        if critical_event:
            self.done = True
            info["message"] = f"Critical event: {critical_event}"
            info["safety"]  = 0.0
            return self.state(), -200.0, True, info

        # Step reward
        speed_error    = abs(self.speed - self.target_speed)
        self.total_speed_error += speed_error
        speed_score    = max(0.0, 1.0 - speed_error / self.MAX_ERROR)

        overspeed_pen  = 0.0
        if self.speed > self.MAX_SPEED:
            overspeed_pen = (self.speed - self.MAX_SPEED) * self.OVERSPEED_WEIGHT

        speed_change     = abs(self.speed - self.prev_speed)
        smoothness_score = max(0.0, 1.0 - speed_change / self.SMOOTH_THRESHOLD)

        step_reward = (
            0.6 * speed_score
            + 0.3 * smoothness_score
            - 0.5 * overspeed_pen
        )
        self.total_step_reward += step_reward

        # Obstacle events
        event_reward = 0.0
        use_obstacles = self.task.get("obstacles", False)
        if use_obstacles and random.random() < 0.05:
            self.total_events += 1
            if self.ttc > 3:
                ev = 10
                self.successful_events += 1
            elif self.ttc > 1:
                ev = 2
            else:
                ev = -20
                self.near_miss_count += 1
                info["near_miss"] = True
            event_reward = self.EVENT_WEIGHT * ev
            self.total_event_reward += event_reward

        # Safety score
        safety_score = 1.0
        if self.collision:
            safety_score -= 1.0
        if self.off_road:
            safety_score -= 0.5
        safety_score -= self.near_miss_count * 0.1
        if self.ttc < self.TTC_THRESHOLD:
            safety_score -= 0.2
        safety_score = max(0.0, safety_score)

        final_reward = (
            self.total_step_reward
            + self.total_event_reward
            + 100.0 * safety_score
        )

        self.steps += 1
        info["safety"] = round(safety_score, 3)

        max_steps = self.task.get("max_steps", 100)
        if self.steps >= max_steps:
            self.done = True
            info["message"] = "Step limit reached."

        return self.state(), round(final_reward, 2), self.done, info

    @staticmethod
    def available_tasks() -> list:
        from tasks import list_tasks
        return list_tasks()
