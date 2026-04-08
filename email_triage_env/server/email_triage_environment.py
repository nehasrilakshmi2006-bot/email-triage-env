"""
Email Triage OpenEnv Environment
Real-world task: AI agent learns to prioritize, categorize, and route emails.
"""
import random
import uuid
from typing import Any

EMAILS = {
    "easy": [
        {
            "id": "e1",
            "subject": "URGENT: Server is down in production",
            "body": "Our main production server crashed 5 minutes ago. Customers cannot access the app. We need immediate help!",
            "sender": "ops-team@company.com",
            "expected_priority": "urgent",
            "expected_category": "technical",
            "expected_route": "engineering",
        },
        {
            "id": "e2",
            "subject": "Happy Birthday wishes",
            "body": "Hey, just wanted to wish you a happy birthday! Hope you have a great day.",
            "sender": "friend@personal.com",
            "expected_priority": "low",
            "expected_category": "personal",
            "expected_route": "no_action",
        },
        {
            "id": "e3",
            "subject": "Invoice #1042 due today",
            "body": "Please find attached Invoice #1042 for $5000 due today. Kindly process the payment at the earliest.",
            "sender": "billing@vendor.com",
            "expected_priority": "high",
            "expected_category": "billing",
            "expected_route": "finance",
        },
    ],
    "medium": [
        {
            "id": "m1",
            "subject": "Re: Partnership Proposal",
            "body": "Following up on our last discussion. We're very interested in a co-marketing deal worth $50K. Our team is waiting for your response before end of quarter.",
            "sender": "partnerships@bigcorp.com",
            "expected_priority": "high",
            "expected_category": "business",
            "expected_route": "sales",
        },
        {
            "id": "m2",
            "subject": "New feature request from enterprise client",
            "body": "Our client Acme Corp (paying $120K/year) is requesting a custom SSO integration. They've mentioned they may cancel if not delivered by next month.",
            "sender": "account-manager@company.com",
            "expected_priority": "urgent",
            "expected_category": "product",
            "expected_route": "engineering",
        },
        {
            "id": "m3",
            "subject": "Quarterly newsletter",
            "body": "Here's our Q1 newsletter. Industry updates, team achievements, upcoming events. Please share with your team.",
            "sender": "newsletter@industry.org",
            "expected_priority": "low",
            "expected_category": "newsletter",
            "expected_route": "no_action",
        },
    ],
    "hard": [
        {
            "id": "h1",
            "subject": "Re: Re: Re: Data breach concern",
            "body": "I've noticed some suspicious login activity on my account. Multiple logins from different countries. I already changed my password but I'm concerned about data exposure. This is the third time I'm following up.",
            "sender": "worried.customer@gmail.com",
            "expected_priority": "urgent",
            "expected_category": "security",
            "expected_route": "security_team",
        },
        {
            "id": "h2",
            "subject": "Interview feedback + offer discussion",
            "body": "Hi, I've completed all 5 interview rounds and HR said I'd hear back this week. I have another offer expiring Friday. The role is senior engineer, and I've been told the team is very interested. Just wanted to check in.",
            "sender": "candidate@gmail.com",
            "expected_priority": "high",
            "expected_category": "hr",
            "expected_route": "hr_team",
        },
        {
            "id": "h3",
            "subject": "Fwd: Legal notice regarding IP dispute",
            "body": "Please see the forwarded legal notice from our attorneys regarding an IP claim filed against our product. Action required within 14 days or we face default judgment. This was forwarded from our CEO.",
            "sender": "ceo-assistant@company.com",
            "expected_priority": "urgent",
            "expected_category": "legal",
            "expected_route": "legal_team",
        },
    ],
}

TASKS = [
    {
        "id": "task_easy",
        "name": "Basic Email Prioritization",
        "description": "Given a simple email, correctly identify its priority (urgent/high/medium/low) and category.",
        "difficulty": "easy",
        "emails": EMAILS["easy"],
    },
    {
        "id": "task_medium",
        "name": "Email Routing",
        "description": "Given moderately complex emails, identify priority, category, AND correct routing destination.",
        "difficulty": "medium",
        "emails": EMAILS["medium"],
    },
    {
        "id": "task_hard",
        "name": "Complex Multi-Factor Triage",
        "description": "Handle complex emails requiring nuanced judgment: security issues, legal notices, time-sensitive HR situations.",
        "difficulty": "hard",
        "emails": EMAILS["hard"],
    },
]


class EmailTriageEnvironment:
    """
    OpenEnv-compatible Email Triage Environment.
    An AI agent reads emails and must correctly triage them.
    """

    def __init__(self):
        self.episode_id = None
        self.task = None
        self.email_queue = []
        self.current_email_index = 0
        self.step_count = 0
        self.total_reward = 0.0
        self.done = False
        self.history = []

    def reset(self, task_id: str = "task_easy") -> dict:
        """Initialize a new episode."""
        self.episode_id = str(uuid.uuid4())
        self.task = next((t for t in TASKS if t["id"] == task_id), TASKS[0])
        self.email_queue = list(self.task["emails"])
        random.shuffle(self.email_queue)
        self.current_email_index = 0
        self.step_count = 0
        self.total_reward = 0.0
        self.done = False
        self.history = []

        current_email = self.email_queue[self.current_email_index]
        return {
            "observation": {
                "task_id": self.task["id"],
                "task_name": self.task["name"],
                "task_description": self.task["description"],
                "email": {
                    "subject": current_email["subject"],
                    "body": current_email["body"],
                    "sender": current_email["sender"],
                },
                "emails_remaining": len(self.email_queue),
                "valid_priorities": ["urgent", "high", "medium", "low"],
                "valid_categories": [
                    "technical", "billing", "personal", "business",
                    "product", "newsletter", "security", "hr", "legal", "other"
                ],
                "valid_routes": [
                    "engineering", "finance", "sales", "hr_team",
                    "legal_team", "security_team", "no_action", "management"
                ],
            },
            "episode_id": self.episode_id,
            "step": 0,
        }

    def step(self, action: dict) -> dict:
        """
        Execute one triage action.
        Action must contain: priority, category, route
        """
        if self.done:
            return {
                "observation": {},
                "reward": 0.0,
                "done": True,
                "info": {"error": "Episode already done. Call reset()."},
            }

        current_email = self.email_queue[self.current_email_index]
        reward, feedback = self._grade(action, current_email)

        self.total_reward += reward
        self.step_count += 1
        self.history.append({
            "step": self.step_count,
            "email_id": current_email["id"],
            "action": action,
            "reward": reward,
            "feedback": feedback,
        })

        self.current_email_index += 1
        if self.current_email_index >= len(self.email_queue):
            self.done = True
            next_obs = {}
        else:
            next_email = self.email_queue[self.current_email_index]
            next_obs = {
                "email": {
                    "subject": next_email["subject"],
                    "body": next_email["body"],
                    "sender": next_email["sender"],
                },
                "emails_remaining": len(self.email_queue) - self.current_email_index,
            }

        return {
            "observation": next_obs,
            "reward": reward,
            "done": self.done,
            "info": {
                "feedback": feedback,
                "step": self.step_count,
                "cumulative_reward": self.total_reward,
                "average_reward": self.total_reward / self.step_count,
            },
        }

    def state(self) -> dict:
        """Return current episode metadata."""
        return {
            "episode_id": self.episode_id,
            "task_id": self.task["id"] if self.task else None,
            "step_count": self.step_count,
            "emails_total": len(self.email_queue),
            "emails_done": self.current_email_index,
            "total_reward": self.total_reward,
            "done": self.done,
        }

    def _grade(self, action: dict, email: dict) -> tuple[float, str]:
        """
        Grader: scores agent action against expected triage.
        Returns (reward: 0.0-1.0, feedback: str)
        """
        priority = str(action.get("priority", "")).lower().strip()
        category = str(action.get("category", "")).lower().strip()
        route = str(action.get("route", "")).lower().strip()

        score = 0.0
        feedbacks = []

        # Priority scoring (0.4 weight)
        if priority == email["expected_priority"]:
            score += 0.4
            feedbacks.append(f"✓ Priority '{priority}' correct")
        else:
            # Partial credit for adjacent priority
            priority_order = ["low", "medium", "high", "urgent"]
            try:
                exp_idx = priority_order.index(email["expected_priority"])
                got_idx = priority_order.index(priority)
                if abs(exp_idx - got_idx) == 1:
                    score += 0.2
                    feedbacks.append(
                        f"~ Priority '{priority}' close but expected '{email['expected_priority']}'"
                    )
                else:
                    feedbacks.append(
                        f"✗ Priority '{priority}' wrong, expected '{email['expected_priority']}'"
                    )
            except ValueError:
                feedbacks.append(f"✗ Priority '{priority}' invalid")

        # Category scoring (0.3 weight)
        if category == email["expected_category"]:
            score += 0.3
            feedbacks.append(f"✓ Category '{category}' correct")
        else:
            feedbacks.append(
                f"✗ Category '{category}' wrong, expected '{email['expected_category']}'"
            )

        # Route scoring (0.3 weight)
        if route == email["expected_route"]:
            score += 0.3
            feedbacks.append(f"✓ Route '{route}' correct")
        else:
            feedbacks.append(
                f"✗ Route '{route}' wrong, expected '{email['expected_route']}'"
            )

        feedback_str = " | ".join(feedbacks)
        return round(min(max(score, 0.0), 1.0), 3), feedback_str

    def list_tasks(self) -> list:
        return [
            {
                "id": t["id"],
                "name": t["name"],
                "description": t["description"],
                "difficulty": t["difficulty"],
            }
            for t in TASKS
        ]
