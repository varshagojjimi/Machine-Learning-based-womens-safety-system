"""Tiny SQLite persistence layer (contacts, incidents, location trail)."""
import json
import sqlite3
import threading
import time

from . import config

_lock = threading.RLock()


class Database:
    def __init__(self, path=None):
        self.path = str(path or config.DB_PATH)
        with self._conn() as c:
            c.executescript("""
            CREATE TABLE IF NOT EXISTS contacts(
                id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, name TEXT, phone TEXT, email TEXT);
            CREATE TABLE IF NOT EXISTS incidents(
                id TEXT PRIMARY KEY, session_id TEXT, status TEXT, created REAL, data TEXT);
            CREATE TABLE IF NOT EXISTS locations(
                incident_id TEXT, ts REAL, lat REAL, lon REAL, accuracy REAL);
            CREATE TABLE IF NOT EXISTS feedback(
                ts REAL, session_id TEXT, incident_id TEXT, label TEXT, scores TEXT);
            """)

    def _conn(self):
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    # contacts
    def add_contact(self, session_id, name, phone="", email=""):
        with _lock, self._conn() as c:
            cur = c.execute("INSERT INTO contacts(session_id,name,phone,email) VALUES(?,?,?,?)",
                            (session_id, name, phone, email))
            return cur.lastrowid

    def contacts(self, session_id):
        with _lock, self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM contacts WHERE session_id=?", (session_id,))]

    def delete_contact(self, session_id, cid):
        with _lock, self._conn() as c:
            c.execute("DELETE FROM contacts WHERE id=? AND session_id=?", (cid, session_id))

    # incidents
    def save_incident(self, inc):
        with _lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO incidents(id,session_id,status,created,data) VALUES(?,?,?,?,?)",
                      (inc["id"], inc["session_id"], inc["status"], inc["created"], json.dumps(inc)))

    def get_incident(self, iid):
        with _lock, self._conn() as c:
            r = c.execute("SELECT data FROM incidents WHERE id=?", (iid,)).fetchone()
            return json.loads(r["data"]) if r else None

    def incidents(self, session_id, limit=20):
        with _lock, self._conn() as c:
            rows = c.execute("SELECT data FROM incidents WHERE session_id=? ORDER BY created DESC LIMIT ?",
                             (session_id, limit)).fetchall()
            return [json.loads(r["data"]) for r in rows]

    # live location trail
    def add_location(self, iid, lat, lon, accuracy=None, ts=None):
        with _lock, self._conn() as c:
            c.execute("INSERT INTO locations VALUES(?,?,?,?,?)", (iid, ts or time.time(), lat, lon, accuracy))

    def trail(self, iid, limit=500):
        with _lock, self._conn() as c:
            rows = c.execute("SELECT ts,lat,lon,accuracy FROM locations WHERE incident_id=? ORDER BY ts DESC LIMIT ?",
                             (iid, limit)).fetchall()
            return [dict(r) for r in reversed(rows)]

    # feedback for future re-training (user said "I'm safe" -> false alarm)
    def add_feedback(self, session_id, incident_id, label, scores):
        with _lock, self._conn() as c:
            c.execute("INSERT INTO feedback VALUES(?,?,?,?,?)", (time.time(), session_id, incident_id, label, json.dumps(scores)))
