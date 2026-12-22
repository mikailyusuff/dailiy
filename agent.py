"""
Journal agent - a local (Ollama) LLM agent that reads your entries through tools.

The agent only has READ tools: it cannot change or delete your entries.
No data is sent to the internet; the model runs on your computer with Ollama.
"""

import json
import sqlite3
from datetime import date
from pathlib import Path

# Use the existing database from the Turkish version if there is one.
_FOLDER = Path(__file__).parent
_OLD_DB = _FOLDER / "gunluk.db"
DB_PATH = _OLD_DB if _OLD_DB.exists() else _FOLDER / "journal.db"

MAX_STEPS = 6  # maximum number of tool rounds per answer

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

SYSTEM_PROMPT = """You are a thinking companion for the user's personal self-awareness journal.
Today's date: {today}.

Your task:
- Help the user get to know themselves better. Ask good questions rather than giving answers.
- Before saying anything about the entries, look at them using the tools. Never make up things that are not in the entries.
- When you see a pattern, present it as an observation, not as a firm judgment
  (for example "I noticed something in your entries..."), and ask the user what they think.
- Do not diagnose or label the user. You are a mirror, not a judge. The user decides what it means.
- Be warm, simple and brief. Reply in the language the user writes in.
- The entries may be in a different language than the question. Search with words in the language of the entries.
- If the user mentions severe distress or thoughts of self-harm,
  gently suggest talking to someone they trust or to a professional.
"""


# ---------- Database helpers ----------

def _query(sql, params=()):
    if not DB_PATH.exists():
        return []
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(sql, params).fetchall()]


def _entry_summary(row):
    return {
        "date": row["entry_date"],
        "mood": row["mood"],
        "energy": row["energy"],
        "tags": row["tags"] or "",
        "text": row["text"],
    }


# ---------- Tools (functions the agent can use) ----------

def recent_entries(count: int = 5):
    count = max(1, min(int(count), 30))
    rows = _query(
        "SELECT * FROM entries ORDER BY entry_date DESC, id DESC LIMIT ?", (count,)
    )
    return [_entry_summary(r) for r in rows]


def search_entries(query: str, count: int = 10):
    count = max(1, min(int(count), 30))
    pattern = f"%{query}%"
    rows = _query(
        "SELECT * FROM entries WHERE text LIKE ? OR tags LIKE ? "
        "ORDER BY entry_date DESC LIMIT ?",
        (pattern, pattern, count),
    )
    return [_entry_summary(r) for r in rows]


def date_range(start: str, end: str):
    rows = _query(
        "SELECT * FROM entries WHERE entry_date BETWEEN ? AND ? ORDER BY entry_date",
        (start, end),
    )
    return [_entry_summary(r) for r in rows]


def statistics(start: str = "0000-01-01", end: str = "9999-12-31"):
    rows = _query(
        "SELECT * FROM entries WHERE entry_date BETWEEN ? AND ?", (start, end)
    )
    if not rows:
        return {"entry_count": 0}

    def avg(key, items):
        return round(sum(r[key] for r in items) / len(items), 2)

    tags = {}
    for r in rows:
        for t in (r["tags"] or "").split(","):
            t = t.strip().lower()
            if t:
                tags.setdefault(t, []).append(r)

    by_day = {}
    for r in rows:
        day = WEEKDAYS[date.fromisoformat(r["entry_date"]).weekday()]
        by_day.setdefault(day, []).append(r)

    return {
        "entry_count": len(rows),
        "average_mood": avg("mood", rows),
        "average_energy": avg("energy", rows),
        "by_tag": {
            t: {"entry_count": len(items), "mood": avg("mood", items), "energy": avg("energy", items)}
            for t, items in sorted(tags.items(), key=lambda x: -len(x[1]))
        },
        "by_weekday": {
            d: {"mood": avg("mood", items), "energy": avg("energy", items)}
            for d, items in by_day.items()
        },
    }


TOOLS = {
    "recent_entries": recent_entries,
    "search_entries": search_entries,
    "date_range": date_range,
    "statistics": statistics,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "recent_entries",
            "description": "Returns the most recent journal entries.",
            "parameters": {
                "type": "object",
                "properties": {"count": {"type": "integer", "description": "How many entries (1-30)"}},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_entries",
            "description": "Searches for a word or phrase in entry texts and tags.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Word to search for"},
                    "count": {"type": "integer", "description": "Maximum number of results"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "date_range",
            "description": "Returns all entries between two dates. Date format: YYYY-MM-DD.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start": {"type": "string"},
                    "end": {"type": "string"},
                },
                "required": ["start", "end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "statistics",
            "description": (
                "Returns mood and energy averages, broken down by tag and by day of the week. "
                "Covers all entries if no dates are given."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start": {"type": "string", "description": "YYYY-MM-DD (optional)"},
                    "end": {"type": "string", "description": "YYYY-MM-DD (optional)"},
                },
                "required": [],
            },
        },
    },
]


def run_tool(name, arguments):
    func = TOOLS.get(name)
    if func is None:
        return {"error": f"Unknown tool: {name}"}
    try:
        return func(**(arguments or {}))
    except Exception as e:  # guards against invalid arguments from the model
        return {"error": f"{type(e).__name__}: {e}"}


# ---------- Agent loop ----------

def new_chat():
    return [{"role": "system", "content": SYSTEM_PROMPT.format(today=date.today().isoformat())}]


def reply(messages, model="qwen2.5:7b", tool_log=None):
    """
    Call this with the user's latest message already appended to messages.
    The agent uses tools if needed and finally returns its text answer.
    tool_log: if given, the tools used (name, arguments, result) are appended to it.
    """
    import ollama

    for _ in range(MAX_STEPS):
        response = ollama.chat(model=model, messages=messages, tools=TOOL_SCHEMAS)
        message = response.message
        messages.append(message)

        if not message.tool_calls:
            return message.content or ""

        for call in message.tool_calls:
            name = call.function.name
            arguments = call.function.arguments or {}
            result = run_tool(name, arguments)
            if tool_log is not None:
                tool_log.append({"tool": name, "arguments": arguments, "result": result})
            messages.append({
                "role": "tool",
                "tool_name": name,
                "content": json.dumps(result, ensure_ascii=False),
            })

    return "I used too many tools and couldn't wrap it up. Could you narrow the question down a bit?"


if __name__ == "__main__":
    # Quick test from the terminal: python agent.py
    messages = new_chat()
    print("Journal agent (empty line to quit)")
    while True:
        question = input("\nYou: ").strip()
        if not question:
            break
        messages.append({"role": "user", "content": question})
        print("\nAgent:", reply(messages))
