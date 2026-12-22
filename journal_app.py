"""
Self-awareness journal
To run:
    pip install streamlit pandas ollama
    streamlit run journal_app.py --server.address localhost

All data is stored locally in a SQLite file next to this script
(journal.db, or gunluk.db if you already have one from the Turkish version).
"""

import sqlite3
from datetime import datetime, date

import pandas as pd
import streamlit as st

import agent
from agent import DB_PATH


# ---------- Database ----------

def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            entry_date TEXT NOT NULL,
            text TEXT NOT NULL,
            mood INTEGER NOT NULL,
            energy INTEGER NOT NULL,
            tags TEXT
        )
        """
    )
    return conn


def add_entry(entry_date, text, mood, energy, tags):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO entries (created_at, entry_date, text, mood, energy, tags) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (datetime.now().isoformat(timespec="seconds"), entry_date.isoformat(),
             text.strip(), mood, energy, tags.strip()),
        )


def delete_entry(entry_id):
    with get_conn() as conn:
        conn.execute("DELETE FROM entries WHERE id = ?", (entry_id,))


def load_entries():
    with get_conn() as conn:
        df = pd.read_sql_query("SELECT * FROM entries ORDER BY entry_date DESC, id DESC", conn)
    if not df.empty:
        df["entry_date"] = pd.to_datetime(df["entry_date"])
    return df


# ---------- Pages ----------

def page_write():
    st.header("How are you today?")
    with st.form("new_entry", clear_on_submit=True):
        entry_date = st.date_input("Date", value=date.today())
        text = st.text_area(
            "What happened, what did you feel, what did you think?",
            height=220,
            placeholder="Write it as it is, without judging...",
        )
        col1, col2 = st.columns(2)
        mood = col1.slider("Mood", 1, 5, 3, help="1 = very bad, 5 = very good")
        energy = col2.slider("Energy", 1, 5, 3, help="1 = exhausted, 5 = full of energy")
        tags = st.text_input("Tags (comma-separated)", placeholder="school, family, project, prayer...")
        if st.form_submit_button("Save"):
            if not text.strip():
                st.warning("Write something, even if it's just a few words.")
            else:
                add_entry(entry_date, text, mood, energy, tags)
                st.success("Saved.")


def page_history():
    st.header("Past entries")
    df = load_entries()
    if df.empty:
        st.info("No entries yet.")
        return

    search = st.text_input("Search entries")
    if search:
        mask = df["text"].str.contains(search, case=False, na=False) | \
               df["tags"].str.contains(search, case=False, na=False)
        df = df[mask]

    for _, row in df.iterrows():
        title = f"{row['entry_date']:%d.%m.%Y}  ·  mood {row['mood']}/5  ·  energy {row['energy']}/5"
        with st.expander(title):
            st.write(row["text"])
            if row["tags"]:
                st.caption(f"Tags: {row['tags']}")
            if st.button("Delete", key=f"del_{row['id']}"):
                delete_entry(int(row["id"]))
                st.rerun()


def page_insights():
    st.header("Patterns")
    df = load_entries()
    if len(df) < 3:
        st.info("Keep writing for a few more days to get meaningful charts.")
        return

    daily = df.groupby("entry_date")[["mood", "energy"]].mean().sort_index()
    daily.columns = ["Mood", "Energy"]
    st.subheader("Over time")
    st.line_chart(daily)

    st.subheader("Average by day of the week")
    by_weekday = df.groupby(df["entry_date"].dt.weekday)[["mood", "energy"]].mean()
    by_weekday.index = [agent.WEEKDAYS[i] for i in by_weekday.index]
    by_weekday.columns = ["Mood", "Energy"]
    st.bar_chart(by_weekday)

    tag_series = (
        df.assign(tag=df["tags"].fillna("").str.split(","))
          .explode("tag")
          .assign(tag=lambda d: d["tag"].str.strip().str.lower())
    )
    tag_series = tag_series[tag_series["tag"] != ""]
    if not tag_series.empty:
        st.subheader("Average mood by tag")
        tag_stats = tag_series.groupby("tag").agg(
            entries=("id", "count"), mood=("mood", "mean")
        ).sort_values("entries", ascending=False)
        st.dataframe(tag_stats.round(2))

    st.caption("This is a mirror, not a judge. You decide what it means.")


def page_chat():
    st.header("Chat")
    st.caption("The agent can only read your entries. Everything runs on your computer with Ollama.")

    model = st.sidebar.text_input("Ollama model", value="qwen2.5:7b")
    if st.sidebar.button("New chat"):
        st.session_state.pop("messages", None)
        st.session_state.pop("visible", None)

    if "messages" not in st.session_state:
        st.session_state.messages = agent.new_chat()
        st.session_state.visible = []  # (role, text, tool log)

    for role, text, log in st.session_state.visible:
        with st.chat_message(role):
            if log:
                with st.expander(f"Tools used ({len(log)})"):
                    st.json(log)
            st.markdown(text)

    question = st.chat_input("Ask something about your entries or just start talking...")
    if not question:
        if not st.session_state.visible:
            st.info(
                "Examples: \"How was my week?\", \"How is my mood on days I work on projects?\", "
                "\"Do you see anything that keeps coming up in my entries?\""
            )
        return

    st.session_state.visible.append(("user", question, None))
    with st.chat_message("user"):
        st.markdown(question)

    st.session_state.messages.append({"role": "user", "content": question})
    log = []
    with st.chat_message("assistant"):
        with st.spinner("Looking at your entries..."):
            try:
                answer = agent.reply(st.session_state.messages, model=model, tool_log=log)
            except ModuleNotFoundError:
                answer = "The `ollama` package is not installed. In the terminal: `pip install ollama`"
            except Exception as e:
                answer = (
                    f"I couldn't reach the model: `{e}`\n\n"
                    f"Is Ollama running, and has `{model}` been downloaded? "
                    f"In the terminal: `ollama pull {model}`"
                )
                st.session_state.messages.pop()  # remove the failed question from the history
        if log:
            with st.expander(f"Tools used ({len(log)})"):
                st.json(log)
        st.markdown(answer)
    st.session_state.visible.append(("assistant", answer, log))


# ---------- App ----------

st.set_page_config(page_title="My Journal", page_icon="📓", layout="centered")
page = st.sidebar.radio("Page", ["Write", "History", "Patterns", "Chat"])
{"Write": page_write, "History": page_history, "Patterns": page_insights, "Chat": page_chat}[page]()
