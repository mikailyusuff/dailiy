# Self-Awareness Journal with a Local AI Agent

A personal journal app that runs on your own computer. You write a short entry each day and rate your mood and energy. The app shows patterns over time, and an AI agent answers questions about your entries by looking them up itself.

The language model runs locally with Ollama, so your entries are not sent to a cloud service.

## Features

- **Write:** daily entry with mood (1–5), energy (1–5) and tags
- **History:** read, search and delete past entries
- **Patterns:** mood and energy over time, averages by weekday and by tag
- **Chat:** talk to an agent that reads your entries and shows which tools it used

## How the agent works

The agent uses a tool-calling loop (ReAct style):

1. Your question goes to the model together with the tool descriptions.
2. The model decides which tool to call and with which arguments.
3. The app runs the tool and returns the result to the model.
4. The model calls another tool or writes its answer. The limit is 6 rounds per question.

| Tool | Purpose |
|---|---|
| `recent_entries` | Get the latest entries |
| `search_entries` | Search texts and tags for a word or phrase |
| `date_range` | Get all entries between two dates |
| `statistics` | Mood and energy averages by tag and weekday |

All tools are read-only, so the agent cannot change or delete entries. Its instructions tell it to offer observations and questions, not diagnoses.

## Tech stack

Python, Streamlit, pandas, SQLite, Ollama (`qwen2.5:7b`)

## Installation

You need Python 3 and [Ollama](https://ollama.com). The 7B model is a download of about 4.7 GB and works best with at least 8 GB of RAM.

On Linux or macOS, in the project folder:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install streamlit pandas ollama
ollama pull qwen2.5:7b
```

On Windows, activate the environment with `.venv\Scripts\activate` instead.

## Usage

```bash
streamlit run journal_app.py --server.address localhost
```

The app opens at `http://localhost:8501`. The `--server.address localhost` option keeps other devices on your network from opening it.

If the model is too slow, pull a smaller one (`ollama pull qwen2.5:3b`) and enter its name in the sidebar of the Chat page.

You can also use the agent in the terminal:

```bash
python agent.py
```

Example questions:

- How was my week?
- How is my mood on days I work on projects?
- Do you see anything that keeps coming up in my entries?

## Project structure

```
journal_app.py   Streamlit interface and database writes
agent.py         Agent loop, tools and system prompt
journal.db       Your entries (created automatically)
```

If a `gunluk.db` file from the earlier Turkish version is in the folder, the app uses it instead of `journal.db`.

## Privacy

- Entries are stored in a single SQLite file on your computer. The file is **not encrypted**.
- Never commit your database. Add this to `.gitignore`:

```
*.db
.venv/
__pycache__/
```

- Streamlit collects anonymous usage statistics by default. To turn this off, add the following to `~/.streamlit/config.toml`:

```toml
[browser]
gatherUsageStats = false
```

## Limitations

- Small local models can misread entries or draw wrong conclusions. Check the "Tools used" section to see what an answer is based on.
- This is a tool for self-reflection. It does not replace professional help.
