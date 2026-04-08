# 📧 Email Triage OpenEnv

A real-world **OpenEnv** environment where an AI agent learns to triage emails by:
- **Priority**: urgent / high / medium / low
- **Category**: technical, billing, security, legal, hr, business, etc.
- **Routing**: engineering, finance, legal_team, hr_team, etc.

Built for the **Meta PyTorch × Scaler OpenEnv Hackathon 2026**.

---

## 🌍 Environment Description

Real-world problem: Professionals waste hours each day sorting their inbox. This environment trains an AI agent to do it automatically and accurately.

An agent receives emails one at a time and must output a triage decision (priority, category, route). A grader compares the decision to the expected answer and assigns a reward from 0.0 to 1.0.

---

## 🎯 Tasks

| Task ID | Name | Difficulty | Description |
|---|---|---|---|
| `task_easy` | Basic Prioritization | Easy | Simple, obvious emails |
| `task_medium` | Email Routing | Medium | Business/product emails needing correct routing |
| `task_hard` | Complex Triage | Hard | Security, legal, HR — nuanced judgment needed |

---

## 🔁 API

| Endpoint | Method | Description |
|---|---|---|
| `/reset` | POST | Start new episode. Body: `{"task_id": "task_easy"}` |
| `/step` | POST | Submit triage action. Body: `{"action": {"priority": "...", "category": "...", "route": "..."}}` |
| `/state` | GET | Get current episode metadata |
| `/tasks` | GET | List all available tasks |

### Example Action

```json
{
  "action": {
    "priority": "urgent",
    "category": "technical",
    "route": "engineering"
  }
}
```

---

## 📊 Observation Space

```json
{
  "email": {
    "subject": "URGENT: Server is down",
    "body": "Production is down, customers cannot access the app.",
    "sender": "ops-team@company.com"
  },
  "emails_remaining": 3,
  "valid_priorities": ["urgent", "high", "medium", "low"],
  "valid_categories": ["technical", "billing", "personal", ...],
  "valid_routes": ["engineering", "finance", "hr_team", ...]
}
```

---

## 🏆 Reward Function

| Component | Weight | Condition |
|---|---|---|
| Priority | 0.4 | Exact match. Partial 0.2 for adjacent level. |
| Category | 0.3 | Exact match only |
| Route | 0.3 | Exact match only |

Total reward: **0.0 – 1.0**

---

## 🚀 Setup & Run

### Local

```bash
pip install fastapi uvicorn pydantic
uvicorn server.app:app --host 0.0.0.0 --port 7860
```

### Docker

```bash
docker build -t email-triage-env .
docker run -p 7860:7860 email-triage-env
```

---

## 🤖 Running Inference

```bash
export API_BASE_URL=https://api.openai.com/v1
export MODEL_NAME=gpt-4o-mini
export HF_TOKEN=your_token_here
export ENV_BASE_URL=http://localhost:7860

python inference.py
```

---

## 📁 Project Structure

```
email_triage_env/
├── __init__.py
├── openenv.yaml          # Environment manifest
├── inference.py          # Baseline LLM agent (root level)
├── README.md
├── Dockerfile
└── server/
    ├── __init__.py
    ├── app.py            # FastAPI server
    ├── email_triage_environment.py  # Core environment logic
    └── requirements.txt
```
