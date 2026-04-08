"""
FastAPI server for Email Triage OpenEnv Environment
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Any, Optional
from server.email_triage_environment import EmailTriageEnvironment

app = FastAPI(
    title="Email Triage OpenEnv",
    description="An RL environment where an AI agent learns to triage emails by priority, category, and routing.",
    version="1.0.0",
)

# Global environment instance (single session for hackathon scope)
env = EmailTriageEnvironment()


class ResetRequest(BaseModel):
    task_id: Optional[str] = "task_easy"


class StepRequest(BaseModel):
    action: dict


@app.get("/")
def root():
    return {
        "name": "Email Triage OpenEnv",
        "version": "1.0.0",
        "status": "running",
        "endpoints": ["/reset", "/step", "/state", "/tasks"],
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/reset")
def reset(request: ResetRequest = None):
    task_id = (request.task_id if request else None) or "task_easy"
    observation = env.reset(task_id=task_id)
    return observation


@app.post("/step")
def step(request: StepRequest):
    if not request.action:
        raise HTTPException(status_code=400, detail="Action must be provided")
    result = env.step(request.action)
    return result


@app.get("/state")
def state():
    return env.state()


@app.get("/tasks")
def list_tasks():
    return {"tasks": env.list_tasks()}
