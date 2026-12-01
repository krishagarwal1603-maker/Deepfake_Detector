"""One SQLite transaction per completed button action."""
from contextlib import closing
from datetime import datetime, timezone
import sqlite3

from detector import stub_mode
from preprocessing import ROOT


def connect():
    filename = "analysis_history.stub.db" if stub_mode() else "analysis_history.db"
    db = sqlite3.connect(ROOT / filename, timeout=10)
    return db


def table_name(db):
    columns = {"id", "analyzed_at", "filename", "verdict", "score", "frames_analyzed"}
    for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
        existing = {r[0] for r in db.execute("SELECT name FROM pragma_table_info(?)", (name,))}
        if columns <= existing:
            return '"' + name.replace('"', '""') + '"'
    db.execute("""CREATE TABLE IF NOT EXISTS analysis_history (
        id INTEGER PRIMARY KEY, analyzed_at TEXT, filename TEXT,
        verdict TEXT, score REAL, frames_analyzed INTEGER)""")
    return "analysis_history"


def record(filename, result):
    with closing(connect()) as db, db:
        table = table_name(db)
        db.execute(f"""INSERT INTO {table} (analyzed_at, filename, verdict, score, frames_analyzed)
                       VALUES (?, ?, ?, ?, ?)""",
                   (datetime.now(timezone.utc).isoformat(timespec="seconds"), filename,
                    result["verdict"], result["score"], result["frames_analyzed"]))


def recent():
    with closing(connect()) as db, db:
        return db.execute(f"""SELECT analyzed_at, filename, verdict, score, frames_analyzed
                              FROM {table_name(db)} ORDER BY id DESC""").fetchall()

