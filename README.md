# Ex.No.7 – Develop a Prompt-Based Application Tailored to Personal Needs

**Register No.: 212223240046**

---

## Aim

To develop a prompt-based application using ChatGPT that organises daily tasks, and to demonstrate the progression from simple to more advanced prompt designs and their corresponding outputs. The experiment fosters creativity and practical problem-solving while using the capabilities of large language models (LLMs).

## AI Tools Required

- ChatGPT (OpenAI) for prompt design and testing
- Python 3.10+ with the `requests` library (for the command-line prototype)
- An OpenAI API key (optional, only for running the prototype)

---

## Explanation

The application is a **Personal Productivity Assistant** that manages daily tasks, schedules reminders, suggests wellness tips and answers general queries. It interacts in natural language and adapts to the user's changing preferences over time.

**Base Prompt:**

> "Design a personal productivity assistant that can help manage daily tasks, schedule reminders, suggest wellness tips, and answer general queries. The assistant should interact using natural language and be adaptable to the user's changing preferences over time."

---

## Procedure

1. Define the core requirements of the personal productivity assistant.
2. Identify and construct appropriate prompts for each task using an LLM (e.g., ChatGPT).
3. Simulate natural user interaction through a simple interface or command-line system.
4. Collect feedback or inputs from users and adapt responses accordingly.
5. (Optional) Integrate basic memory to simulate preference adaptation.

### Step 1 – Core Requirements

| Feature | Requirement |
|---|---|
| Daily Task Manager | Accept tasks in natural language, organise by priority and deadline, give daily summaries |
| Smart Scheduler | Schedule events and reminders, detect overlapping appointments, suggest free slots |
| Wellness Tips Generator | Suggest hydration, exercise and screen-break tips, adapted to user feedback |
| General Q&A | Answer everyday queries in a short, clear way |
| Adaptability | Remember preferences (e.g., wake-up time, tone, liked and disliked tips) |

### Step 2 – Prompt Progression (Simple to Advanced)

#### Level 1 – Simple Prompt
```
Help me manage my daily tasks.
```
*Expected behaviour:* a generic list of productivity tips, with no real task handling.

#### Level 2 – Clear, Detailed Prompt
```
I am a third-year engineering student. Create a to-do list for today from these
tasks: submit lab record, call mom at 6 PM, study for the DBMS test, go for a walk.
Organise them by priority and give a time for each.
```
*Expected behaviour:* a prioritised, timed schedule for the given tasks.

#### Level 3 – Persona and Structured Prompt
```
Act as a friendly personal productivity assistant. Your jobs are: (1) task
management, (2) scheduling and reminders, (3) wellness tips, (4) answering general
questions. Reply in under 80 words, use a short bullet list when listing items, and
ask a follow-up question only if information is missing.

User: Remind me to call mom at 6 PM and I have a DBMS test tomorrow.
```
*Expected behaviour:* confirms the reminder, suggests a study plan for the test, and keeps the answer short.

#### Level 4 – Structured Output Prompt (for the application)
```
Today is {date}. Convert the user's request into JSON with the keys: title,
due_date (YYYY-MM-DD or null), due_time (HH:MM, 24-hour, or null), and priority
(high, medium or low). Return only valid JSON.

Request: Remind me to call mom at 6 PM tomorrow
```
*Expected output:*
```json
{"title": "Call mom", "due_date": "2026-12-06", "due_time": "18:00", "priority": "medium"}
```

#### Level 5 – Memory-Based Adaptive Prompt
```
You are a personal productivity assistant. Here is what you know about the user:
- Wakes up at 6:30 AM; prefers short, friendly replies
- Likes: morning walks, stretching breaks
- Dislikes: late-night workout tips
- Pending tasks: {tasks}

Suggest three wellness tips for today that match these preferences and fit around
the pending tasks.
```
*Expected behaviour:* personalised tips that respect liked and disliked items.

### Step 3 – Command-Line Prototype (Python)

The prototype simulates natural interaction in the terminal. It uses the LLM to turn natural language into structured tasks, stores tasks and preferences in a JSON file (basic memory), detects clashing appointments, and adapts wellness tips to feedback.

Set the key first:

```bash
export OPENAI_API_KEY="your-key"
# optional: export OPENAI_MODEL="gpt-4o-mini"
```

```python
"""assistant.py - Prompt-based personal productivity assistant (CLI prototype)."""
import os
import json
import datetime

import requests

API_URL = "https://api.openai.com/v1/chat/completions"
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MEMORY_FILE = "memory.json"
PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}

SYSTEM_PROMPT = """You are a friendly personal productivity assistant.
You help with task management, scheduling, wellness tips and general questions.
Reply in under 80 words. Use short bullet points when listing items.
Respect the user's preferences listed below.

User preferences:
{prefs}
"""


# ---------- Memory ----------
def load_memory() -> dict:
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, encoding="utf-8") as f:
            return json.load(f)
    return {"preferences": {"liked": [], "disliked": [], "notes": []}, "tasks": []}


def save_memory(memory: dict) -> None:
    with open(MEMORY_FILE, "w", encoding="utf-8") as f:
        json.dump(memory, f, indent=2)


# ---------- LLM call ----------
def chat(messages: list, json_mode: bool = False) -> str:
    payload = {"model": MODEL, "messages": messages}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    r = requests.post(
        API_URL,
        headers={"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"},
        json=payload,
        timeout=60,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def system_message(memory: dict) -> dict:
    return {
        "role": "system",
        "content": SYSTEM_PROMPT.format(prefs=json.dumps(memory["preferences"], indent=2)),
    }


# ---------- Features ----------
def parse_task(text: str) -> dict:
    """Level 4 prompt: natural language -> structured JSON."""
    today = datetime.date.today().isoformat()
    prompt = (
        f"Today is {today}. Convert the user's request into JSON with keys: title, "
        "due_date (YYYY-MM-DD or null), due_time (HH:MM 24-hour or null), priority "
        f"(high, medium or low). Return only valid JSON.\n\nRequest: {text}"
    )
    reply = chat(
        [{"role": "system", "content": "You return only valid JSON."},
         {"role": "user", "content": prompt}],
        json_mode=True,
    )
    task = json.loads(reply)
    task["priority"] = task.get("priority", "medium").lower()
    if task["priority"] not in PRIORITY_ORDER:
        task["priority"] = "medium"
    task["done"] = False
    return task


def find_conflict(memory: dict, new_task: dict):
    """Return an existing task with the same date and time, if any."""
    if not new_task.get("due_date") or not new_task.get("due_time"):
        return None
    for t in memory["tasks"]:
        if (not t["done"] and t.get("due_date") == new_task["due_date"]
                and t.get("due_time") == new_task["due_time"]):
            return t
    return None


def sort_key(task: dict):
    return (PRIORITY_ORDER[task["priority"]],
            task.get("due_date") or "9999-12-31",
            task.get("due_time") or "99:99")


def add_task(memory: dict, text: str) -> None:
    task = parse_task(text)
    clash = find_conflict(memory, task)
    if clash:
        print(f"Warning: '{clash['title']}' is already scheduled at {clash['due_time']} "
              f"on {clash['due_date']}.")
    memory["tasks"].append(task)
    save_memory(memory)
    print(f"Added: {task['title']} | {task.get('due_date')} {task.get('due_time')} "
          f"| priority: {task['priority']}")


def list_tasks(memory: dict) -> None:
    pending = sorted([t for t in memory["tasks"] if not t["done"]], key=sort_key)
    if not pending:
        print("No pending tasks.")
        return
    for i, t in enumerate(pending, 1):
        print(f"{i}. [{t['priority']}] {t['title']} - {t.get('due_date')} {t.get('due_time')}")


def daily_summary(memory: dict) -> None:
    pending = sorted([t for t in memory["tasks"] if not t["done"]], key=sort_key)
    prompt = ("Give a short daily summary and a suggested order of work for these "
              f"pending tasks:\n{json.dumps(pending, indent=2)}")
    print(chat([system_message(memory), {"role": "user", "content": prompt}]))


def wellness(memory: dict) -> None:
    prompt = ("Suggest three wellness tips for today (hydration, exercise, screen-time "
              "breaks) that match my liked and disliked items.")
    print(chat([system_message(memory), {"role": "user", "content": prompt}]))


def ask(memory: dict, question: str) -> None:
    print(chat([system_message(memory), {"role": "user", "content": question}]))


def main() -> None:
    memory = load_memory()
    print("Personal Productivity Assistant. Commands:\n"
          "  add <task in plain English> | list | summary | wellness | ask <question>\n"
          "  like <thing> | dislike <thing> | note <preference> | quit")
    while True:
        line = input("\nYou: ").strip()
        if not line:
            continue
        cmd, _, rest = line.partition(" ")
        cmd = cmd.lower()
        try:
            if cmd == "quit":
                break
            elif cmd == "add" and rest:
                add_task(memory, rest)
            elif cmd == "list":
                list_tasks(memory)
            elif cmd == "summary":
                daily_summary(memory)
            elif cmd == "wellness":
                wellness(memory)
            elif cmd == "ask" and rest:
                ask(memory, rest)
            elif cmd in ("like", "dislike") and rest:
                memory["preferences"][cmd + "d"].append(rest)
                save_memory(memory)
                print(f"Noted. I will remember that you {cmd} {rest}.")
            elif cmd == "note" and rest:
                memory["preferences"]["notes"].append(rest)
                save_memory(memory)
                print("Preference saved.")
            else:
                print("Unknown command. Try: add, list, summary, wellness, ask, like, dislike, note, quit.")
        except Exception as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    main()
```

Run: `python assistant.py`

### Step 4 – Collect Feedback and Adapt

The `like`, `dislike` and `note` commands store feedback in `memory.json`. Every later request includes these preferences in the system prompt, so the assistant's replies change as the user's preferences change.

### Step 5 – Memory (Preference Adaptation)

`memory.json` after a short session:

```json
{
  "preferences": {
    "liked": ["morning walks", "stretching breaks"],
    "disliked": ["late-night workouts"],
    "notes": ["wake up at 6:30 AM", "keep replies short"]
  },
  "tasks": [
    {"title": "Call mom", "due_date": "2026-12-06", "due_time": "18:00",
     "priority": "medium", "done": false}
  ]
}
```

---

## Expected Output

> Sample interaction (illustrative). Replace with your own screenshots or terminal output.

```
You: add Remind me to call mom at 6 PM tomorrow
Added: Call mom | 2026-12-06 18:00 | priority: medium

You: add DBMS test tomorrow, high priority, study today at 8 PM
Added: Study for DBMS test | 2026-12-05 20:00 | priority: high

You: add Team call tomorrow at 6 PM
Warning: 'Call mom' is already scheduled at 18:00 on 2026-12-06.
Added: Team call | 2026-12-06 18:00 | priority: medium

You: list
1. [high] Study for DBMS test - 2026-12-05 20:00
2. [medium] Call mom - 2026-12-06 18:00
3. [medium] Team call - 2026-12-06 18:00

You: like morning walks
Noted. I will remember that you like morning walks.

You: wellness
- Take a 15-minute walk after breakfast.
- Drink a glass of water every 2 hours while studying.
- Stretch for 5 minutes after each hour of screen time.
```

### Example Response by the LLM – Personal Productivity Assistant Features

1. **Daily Task Manager**
   - Accepts tasks in natural language (e.g., "Remind me to call mom at 6 PM").
   - Organises tasks by priority and deadline.
   - Provides daily summaries and pending items.
2. **Smart Scheduler**
   - Schedules events and sets reminders using contextual understanding.
   - Notifies the user of overlapping appointments or free time slots.
3. **Wellness Tips Generator**
   - Suggests daily wellness advice (hydration, exercise, screen-time breaks).
   - Adapts suggestions based on past user preferences and responses.

---

## Evaluation of Prompt Levels

> The scores below are illustrative sample values (1 to 5). Replace them with your own evaluation.

| Prompt Level | Relevance | Structure | Personalisation | Usefulness in App | Total / 20 |
|---|:-:|:-:|:-:|:-:|:-:|
| Level 1 – Simple | 2 | 2 | 1 | 1 | 6 |
| Level 2 – Detailed | 4 | 3 | 2 | 3 | 12 |
| Level 3 – Persona + structured | 4 | 4 | 3 | 4 | 15 |
| Level 4 – Structured output (JSON) | 5 | 5 | 2 | 5 | 17 |
| Level 5 – Memory-based | 5 | 4 | 5 | 5 | 19 |

**Observations**

- Simple prompts give generic answers, while detailed prompts with context give usable schedules.
- A persona and length limit keep replies short and consistent.
- JSON-structured prompts let the program store, sort and check tasks automatically.
- Adding remembered preferences gives the most personalised and useful responses.
- Time-sensitive details (dates, conflicts) are best handled in code, with the LLM used for understanding the language.

---

## Result

The lab exercise resulted in a prototype of a personal assistant powered by large language models. Students were able to:

- Understand how to tailor LLM prompts to real-life applications.
- Foster creativity by designing features suited to their personal or academic lives.
- Learn prompt engineering techniques for optimal interaction with AI tools.
- Experience the versatility and utility of generative AI in solving everyday problems.

The prompt-based personal productivity assistant was developed and executed successfully.
