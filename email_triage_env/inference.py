#!/usr/bin/env python3
"""
inference.py — Email Triage OpenEnv Baseline Agent

Calls the environment via HTTP, uses LLM to triage emails.
Emits structured stdout logs: [START], [STEP], [END].

Usage:
    export API_BASE_URL=https://api.openai.com/v1
    export MODEL_NAME=gpt-4o-mini
    export HF_TOKEN=your_token_here
    export ENV_BASE_URL=http://localhost:7860
    python inference.py
"""

import os
import sys
import json
import time
import requests
from openai import OpenAI

# ── Config from environment variables (required by hackathon spec) ────────────
API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
MODEL_NAME   = os.environ.get("MODEL_NAME",   "gpt-4o-mini")
HF_TOKEN     = os.environ.get("HF_TOKEN",     "")
ENV_BASE_URL = os.environ.get("ENV_BASE_URL", "http://localhost:7860")

# ── OpenAI-compatible client ──────────────────────────────────────────────────
client = OpenAI(
    base_url=API_BASE_URL,
    api_key=HF_TOKEN if HF_TOKEN else "dummy-key",
)

TASKS = ["task_easy", "task_medium", "task_hard"]

SYSTEM_PROMPT = """You are an expert email triage assistant.

Given an email, classify it with these EXACT fields:
  - priority: one of [urgent, high, medium, low]
  - category: one of [technical, billing, personal, business, product, newsletter, security, hr, legal, other]
  - route:    one of [engineering, finance, sales, hr_team, legal_team, security_team, no_action, management]

Rules:
- "urgent"  = immediate action needed (outage, breach, legal deadline)
- "high"    = important, same-day response (invoices, key clients, candidates)
- "medium"  = normal business (general requests, follow-ups)
- "low"     = non-critical (newsletters, personal, general info)

Respond ONLY with valid JSON. No explanation. No markdown fences.
Example: {"priority": "urgent", "category": "technical", "route": "engineering"}
"""

FALLBACK_ACTION = {"priority": "medium", "category": "other", "route": "management"}

VALID_PRIORITIES = {"urgent", "high", "medium", "low"}
VALID_CATEGORIES = {"technical", "billing", "personal", "business", "product",
                    "newsletter", "security", "hr", "legal", "other"}
VALID_ROUTES     = {"engineering", "finance", "sales", "hr_team", "legal_team",
                    "security_team", "no_action", "management"}


def call_llm(subject: str, body: str, sender: str) -> dict:
    """Call LLM to triage one email. Returns action dict."""
    user_message = (
        f"Triage this email:\n\n"
        f"From: {sender}\n"
        f"Subject: {subject}\n"
        f"Body: {body}\n\n"
        f"Return JSON with priority, category, and route."
    )
    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": user_message},
            ],
            max_tokens=80,
            temperature=0.0,
        )
        content = response.choices[0].message.content.strip()

        # Strip markdown fences if present
        if content.startswith("```"):
            parts = content.split("```")
            content = parts[1] if len(parts) > 1 else parts[0]
            if content.startswith("json"):
                content = content[4:]
        content = content.strip()

        action = json.loads(content)
        action["priority"] = str(action.get("priority", "")).lower().strip()
        action["category"] = str(action.get("category", "")).lower().strip()
        action["route"]    = str(action.get("route",    "")).lower().strip()

        if action["priority"] not in VALID_PRIORITIES:
            action["priority"] = FALLBACK_ACTION["priority"]
        if action["category"] not in VALID_CATEGORIES:
            action["category"] = FALLBACK_ACTION["category"]
        if action["route"] not in VALID_ROUTES:
            action["route"] = FALLBACK_ACTION["route"]

        return action

    except Exception as e:
        print(f"LLM call failed: {e}", file=sys.stderr)
        return dict(FALLBACK_ACTION)


def env_reset(task_id: str) -> dict:
    resp = requests.post(f"{ENV_BASE_URL}/reset", json={"task_id": task_id}, timeout=30)
    resp.raise_for_status()
    return resp.json()


def env_step(action: dict) -> dict:
    resp = requests.post(f"{ENV_BASE_URL}/step", json={"action": action}, timeout=30)
    resp.raise_for_status()
    return resp.json()


def env_state() -> dict:
    resp = requests.get(f"{ENV_BASE_URL}/state", timeout=30)
    resp.raise_for_status()
    return resp.json()


def run_task(task_id: str) -> float:
    """Run one full episode. Returns average reward (score 0.0-1.0)."""
    obs      = env_reset(task_id)
    ep_id    = obs.get("episode_id", "unknown")
    task_obs = obs.get("observation", {})
    email    = task_obs.get("email", {})

    # [START]
    print(json.dumps({
        "type":       "[START]",
        "task_id":    task_id,
        "task_name":  task_obs.get("task_name", task_id),
        "episode_id": ep_id,
        "timestamp":  time.time(),
    }), flush=True)

    step_num     = 0
    total_reward = 0.0
    done         = False

    while not done:
        step_num += 1
        action = call_llm(
            subject=email.get("subject", ""),
            body=email.get("body", ""),
            sender=email.get("sender", ""),
        )

        result       = env_step(action)
        reward       = float(result.get("reward", 0.0))
        done         = bool(result.get("done", True))
        info         = result.get("info", {})
        total_reward += reward

        # [STEP]
        print(json.dumps({
            "type":              "[STEP]",
            "task_id":           task_id,
            "episode_id":        ep_id,
            "step":              step_num,
            "action":            action,
            "reward":            round(reward, 4),
            "cumulative_reward": round(total_reward, 4),
            "done":              done,
            "feedback":          info.get("feedback", ""),
        }), flush=True)

        if not done:
            next_obs = result.get("observation", {})
            email    = next_obs.get("email", email)

    final_state  = env_state()
    server_total = float(final_state.get("total_reward", total_reward))
    avg_reward   = server_total / max(step_num, 1)

    # [END]
    print(json.dumps({
        "type":           "[END]",
        "task_id":        task_id,
        "episode_id":     ep_id,
        "total_steps":    step_num,
        "total_reward":   round(server_total, 4),
        "average_reward": round(avg_reward, 4),
        "score":          round(avg_reward, 4),
    }), flush=True)

    return avg_reward


def main():
    print(f"Email Triage Inference | model={MODEL_NAME} | env={ENV_BASE_URL}",
          file=sys.stderr, flush=True)

    # Wait for environment to be ready (up to 60s)
    for attempt in range(12):
        try:
            r = requests.get(f"{ENV_BASE_URL}/health", timeout=5)
            if r.status_code == 200:
                print("Environment ready.", file=sys.stderr, flush=True)
                break
        except Exception:
            pass
        print(f"Waiting for env... ({attempt+1}/12)", file=sys.stderr, flush=True)
        time.sleep(5)

    all_scores = {}

    for task_id in TASKS:
        print(f"\n{'='*50}", file=sys.stderr, flush=True)
        print(f"Running: {task_id}", file=sys.stderr, flush=True)
        try:
            score = run_task(task_id)
            all_scores[task_id] = score
            print(f"Score: {score:.4f}", file=sys.stderr, flush=True)
        except Exception as e:
            print(f"Task {task_id} FAILED: {e}", file=sys.stderr, flush=True)
            all_scores[task_id] = 0.0

    print("\n" + "="*50, file=sys.stderr, flush=True)
    print("FINAL SCORES:", file=sys.stderr, flush=True)
    for tid, sc in all_scores.items():
        print(f"  {tid}: {sc:.4f}", file=sys.stderr, flush=True)
    overall = sum(all_scores.values()) / len(all_scores)
    print(f"  OVERALL: {overall:.4f}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
