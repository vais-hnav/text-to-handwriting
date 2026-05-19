from __future__ import annotations

import hashlib
import secrets
import shutil
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from . import config

DATABASE_PATH = config.PROJECT_ROOT / "data" / "app.sqlite3"
UPLOAD_ROOT = config.PROJECT_ROOT / "data" / "uploads"
GENERATION_ROOT = config.PROJECT_ROOT / "data" / "generations"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect() -> sqlite3.Connection:
    DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db() -> None:
    with connect() as db:
        db.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                salt TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                user_id INTEGER,
                is_guest INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                last_seen_at TEXT NOT NULL,
                FOREIGN KEY(user_id) REFERENCES users(id)
            );

            CREATE TABLE IF NOT EXISTS samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                owner_key TEXT NOT NULL,
                original_name TEXT NOT NULL,
                stored_name TEXT NOT NULL,
                path TEXT NOT NULL,
                transcription TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS generations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                owner_key TEXT NOT NULL,
                prompt TEXT NOT NULL,
                page_path TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_samples_owner_key ON samples(owner_key);
            CREATE INDEX IF NOT EXISTS idx_generations_owner_key ON generations(owner_key);
            CREATE INDEX IF NOT EXISTS idx_sessions_last_seen_at ON sessions(last_seen_at);
            """
        )
        columns = {
            row["name"]
            for row in db.execute("PRAGMA table_info(samples)").fetchall()
        }
        if "transcription" not in columns:
            db.execute("ALTER TABLE samples ADD COLUMN transcription TEXT NOT NULL DEFAULT ''")


def cleanup_expired_guest_sessions(retention_days: int = config.SESSION_RETENTION_DAYS) -> None:
    cutoff = datetime.now(timezone.utc).timestamp() - (retention_days * 24 * 60 * 60)
    with connect() as db:
        expired = list(
            db.execute(
                """
                SELECT id FROM sessions
                WHERE is_guest = 1 AND user_id IS NULL AND strftime('%s', last_seen_at) < ?
                """,
                (cutoff,),
            )
        )
        for session in expired:
            owner_key = f"guest:{session['id']}"
            for sample in db.execute("SELECT path FROM samples WHERE owner_key = ?", (owner_key,)):
                sample_path = Path(sample["path"])
                if sample_path.exists():
                    sample_path.unlink()
            for generation in db.execute("SELECT page_path FROM generations WHERE owner_key = ?", (owner_key,)):
                page_path = Path(generation["page_path"])
                if page_path.parent.exists():
                    shutil.rmtree(page_path.parent, ignore_errors=True)
            db.execute("DELETE FROM samples WHERE owner_key = ?", (owner_key,))
            db.execute("DELETE FROM generations WHERE owner_key = ?", (owner_key,))
            db.execute("DELETE FROM sessions WHERE id = ?", (session["id"],))


def hash_password(password: str, salt: str | None = None) -> tuple[str, str]:
    chosen_salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        chosen_salt.encode("utf-8"),
        200_000,
    ).hex()
    return digest, chosen_salt


def verify_password(password: str, password_hash: str, salt: str) -> bool:
    digest, _ = hash_password(password, salt)
    return secrets.compare_digest(digest, password_hash)


def create_user(email: str, password: str) -> sqlite3.Row:
    normalized_email = email.strip().lower()
    password_hash, salt = hash_password(password)
    with connect() as db:
        db.execute(
            "INSERT INTO users (email, password_hash, salt, created_at) VALUES (?, ?, ?, ?)",
            (normalized_email, password_hash, salt, utc_now()),
        )
        user = db.execute("SELECT * FROM users WHERE email = ?", (normalized_email,)).fetchone()
        if user is None:
            raise RuntimeError("Could not create user.")
        return user


def authenticate_user(email: str, password: str) -> sqlite3.Row | None:
    with connect() as db:
        user = db.execute("SELECT * FROM users WHERE email = ?", (email.strip().lower(),)).fetchone()
    if user is None:
        return None
    if not verify_password(password, user["password_hash"], user["salt"]):
        return None
    return user


def create_session(user_id: int | None = None, is_guest: bool = True) -> str:
    session_id = secrets.token_urlsafe(32)
    with connect() as db:
        db.execute(
            "INSERT INTO sessions (id, user_id, is_guest, created_at, last_seen_at) VALUES (?, ?, ?, ?, ?)",
            (session_id, user_id, int(is_guest), utc_now(), utc_now()),
        )
    return session_id


def get_session(session_id: str | None) -> sqlite3.Row | None:
    if not session_id:
        return None
    with connect() as db:
        session = db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if session is not None:
            db.execute("UPDATE sessions SET last_seen_at = ? WHERE id = ?", (utc_now(), session_id))
        return session


def delete_session(session_id: str) -> None:
    with connect() as db:
        db.execute("DELETE FROM sessions WHERE id = ?", (session_id,))


def get_user(user_id: int | None) -> sqlite3.Row | None:
    if user_id is None:
        return None
    with connect() as db:
        return db.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()


def owner_key_for_session(session: sqlite3.Row) -> str:
    if session["user_id"] is not None and not bool(session["is_guest"]):
        return f"user:{session['user_id']}"
    return f"guest:{session['id']}"


def migrate_owner(old_owner_key: str, new_owner_key: str) -> None:
    with connect() as db:
        db.execute("UPDATE samples SET owner_key = ? WHERE owner_key = ?", (new_owner_key, old_owner_key))
        db.execute("UPDATE generations SET owner_key = ? WHERE owner_key = ?", (new_owner_key, old_owner_key))


def add_sample(
    owner_key: str,
    original_name: str,
    content: bytes,
    transcription: str = "",
) -> sqlite3.Row:
    clean_transcription = " ".join(transcription.strip().split())
    suffix = Path(original_name).suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg"}:
        suffix = ".png"
    stored_name = f"{secrets.token_hex(12)}{suffix}"
    folder = UPLOAD_ROOT / owner_key.replace(":", "_")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / stored_name
    path.write_bytes(content)
    with connect() as db:
        db.execute(
            """
            INSERT INTO samples
                (owner_key, original_name, stored_name, path, transcription, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (owner_key, original_name, stored_name, str(path), clean_transcription, utc_now()),
        )
        sample = db.execute("SELECT * FROM samples WHERE owner_key = ? ORDER BY id DESC LIMIT 1", (owner_key,)).fetchone()
        if sample is None:
            raise RuntimeError("Could not store sample.")
        return sample


def list_samples(owner_key: str) -> list[sqlite3.Row]:
    with connect() as db:
        return list(
            db.execute(
                """
                SELECT * FROM samples
                WHERE owner_key = ?
                ORDER BY
                    CASE WHEN transcription != '' THEN 0 ELSE 1 END,
                    created_at DESC
                """,
                (owner_key,),
            )
        )


def sample_count(owner_key: str) -> int:
    with connect() as db:
        row = db.execute("SELECT COUNT(*) AS count FROM samples WHERE owner_key = ?", (owner_key,)).fetchone()
    return int(row["count"]) if row is not None else 0


def get_sample(sample_id: int, owner_key: str) -> sqlite3.Row | None:
    with connect() as db:
        return db.execute(
            "SELECT * FROM samples WHERE id = ? AND owner_key = ?",
            (sample_id, owner_key),
        ).fetchone()


def delete_sample(sample_id: int, owner_key: str) -> None:
    sample = get_sample(sample_id, owner_key)
    if sample is not None:
        path = Path(sample["path"])
        if path.exists():
            path.unlink()
    with connect() as db:
        db.execute("DELETE FROM samples WHERE id = ? AND owner_key = ?", (sample_id, owner_key))


def add_generation(owner_key: str, prompt: str, page_path: Path) -> sqlite3.Row:
    with connect() as db:
        db.execute(
            "INSERT INTO generations (owner_key, prompt, page_path, created_at) VALUES (?, ?, ?, ?)",
            (owner_key, prompt, str(page_path), utc_now()),
        )
        generation = db.execute(
            "SELECT * FROM generations WHERE owner_key = ? ORDER BY id DESC LIMIT 1",
            (owner_key,),
        ).fetchone()
        if generation is None:
            raise RuntimeError("Could not store generation.")
        return generation


def list_generations(owner_key: str) -> list[sqlite3.Row]:
    with connect() as db:
        return list(db.execute("SELECT * FROM generations WHERE owner_key = ? ORDER BY created_at DESC", (owner_key,)))


def get_generation(generation_id: int, owner_key: str) -> sqlite3.Row | None:
    with connect() as db:
        return db.execute(
            "SELECT * FROM generations WHERE id = ? AND owner_key = ?",
            (generation_id, owner_key),
        ).fetchone()


def generation_output_dir(owner_key: str) -> Path:
    folder = GENERATION_ROOT / owner_key.replace(":", "_") / secrets.token_hex(8)
    folder.mkdir(parents=True, exist_ok=True)
    return folder
