import sqlite3
import os

# Always create DB in project root
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "emotions.db")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS emotion_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            emotion TEXT,
            confidence REAL
        )
    """)

    conn.commit()
    conn.close()

def insert_emotion(timestamp, emotion, confidence):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute(
        "INSERT INTO emotion_log (timestamp, emotion, confidence) VALUES (?, ?, ?)",
        (timestamp, emotion, confidence)
    )

    conn.commit()
    conn.close()
