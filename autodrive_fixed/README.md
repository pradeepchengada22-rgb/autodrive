# AutoDrive OpenEnv

An autonomous driving RL environment with speed control, safety scoring, and event handling.

## Overview

The agent controls a vehicle navigating a road. It must maintain target speed, avoid collisions, and handle random obstacle and pedestrian events. Three task difficulties test progressively harder scenarios.

## Action space

| Action | Effect |
|---|---|
| `accelerate` | Speed +2 |
| `brake` | Speed −2 |
| `maintain` | Speed unchanged |

## Observation space

| Field | Type | Description |
|---|---|---|
| `speed` | float | Current vehicle speed (km/h) |
| `target_speed` | float | Target speed to maintain |
| `distance` | float | Distance to obstacle ahead (m) |
| `ttc` | float | Time to collision (seconds) |

## Tasks

| Task | Description | max_steps |
|---|---|---|
| `easy` | Straight road, no obstacles | 50 |
| `medium` | Obstacles, safe following distance | 75 |
| `hard` | Pedestrians + emergency braking | 100 |

## Reward

- Step reward: `0.6 * speed_score + 0.3 * smoothness_score − overspeed_penalty`
- Safety bonus: up to +100 per episode
- Collision: −200 (immediate episode end)
- Near miss: −0.1 per event

## Baseline scores (rule-based agent)

| Task | Score |
|---|---|
| easy | ~0.82 |
| medium | ~0.70 |
| hard | ~0.55 |

## Setup

```bash
pip install -r requirements.txt
```

## Run server

```bash
uvicorn server.app:app --host 0.0.0.0 --port 7860
```

## Docker

```bash
docker build -t autodrive .
docker run -p 7860:7860 autodrive
```

## Inference

```bash
export HF_TOKEN=your_token
export MODEL_NAME=Qwen/Qwen2.5-72B-Instruct
python inference.py
```

## API endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Environment info |
| POST | `/reset` | Reset env for a task |
| POST | `/step` | Take an action |
| GET | `/state` | Current observation |
| GET | `/tasks` | List available tasks |
