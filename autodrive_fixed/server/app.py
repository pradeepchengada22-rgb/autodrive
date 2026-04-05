import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "env"))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import uvicorn

from env.driving_env import DrivingEnv

app = FastAPI(
    title="AutoDrive OpenEnv",
    description="Autonomous driving RL environment — speed control, safety scoring, event handling.",
    version="1.0.0",
)

envs: dict = {}


class ResetRequest(BaseModel):
    task_name: Optional[str] = "easy"


class StepRequest(BaseModel):
    action:    Optional[str]   = None
    acceleration: Optional[float] = None
    task_name: Optional[str]   = "easy"


@app.get("/")
def root():
    return {
        "name":      "AutoDrive OpenEnv",
        "version":   "1.0.0",
        "tasks":     ["easy", "medium", "hard"],
        "actions":   ["accelerate", "brake", "maintain"],
        "endpoints": ["POST /reset", "POST /step", "GET /state", "GET /tasks"],
    }


@app.post("/reset")
def reset(request: ResetRequest = ResetRequest()):
    task_name = request.task_name or "easy"
    try:
        env   = DrivingEnv(task_name=task_name)
        state = env.reset()
        envs[task_name] = env
        return {
            "observation": state,
            "task":        task_name,
            "done":        False,
            "message":     f"Environment reset for task '{task_name}'",
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/step")
def step(request: StepRequest):
    task_name = request.task_name or "easy"
    if task_name not in envs:
        env = DrivingEnv(task_name=task_name)
        env.reset()
        envs[task_name] = env
    env = envs[task_name]

    if request.action:
        state, reward, done, info = env.step(request.action)
    else:
        acc = request.acceleration if request.acceleration is not None else 0.0
        state, reward, done, info = env.step({"acceleration": acc})

    return {
        "observation": state,
        "reward":      reward,
        "done":        done,
        "info":        info,
    }


@app.get("/state")
def get_state(task_name: str = "easy"):
    if task_name not in envs:
        raise HTTPException(status_code=400, detail=f"Call POST /reset first for task '{task_name}'.")
    return {"observation": envs[task_name].state()}


@app.get("/tasks")
def list_tasks():
    return {
        "tasks": [
            {"name": "easy",   "description": "Straight road, maintain target speed", "max_steps": 50},
            {"name": "medium", "description": "Road with obstacles, safe following distance", "max_steps": 75},
            {"name": "hard",   "description": "Emergency braking, pedestrians, tight steps", "max_steps": 100},
        ]
    }


def main():
    uvicorn.run(app, host="0.0.0.0", port=7860)


if __name__ == "__main__":
    main()
