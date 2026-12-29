"""Private per-project assets, immutable outputs and a durable SQLite job queue."""

import hashlib
import os
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

ROOT = (
    Path(os.environ.get("FLINT_DATA", "~/.local/share/flint-platform"))
    .expanduser()
    .resolve()
)
APP_QUOTA = int(os.environ.get("FLINT_APP_BYTES", str(4 << 30)))
UPLOAD_LIMIT = int(os.environ.get("FLINT_UPLOAD_BYTES", str(64 << 20)))
FREE_RESERVE = int(os.environ.get("FLINT_RESERVE_BYTES", str(2 << 30)))
SCHEMA = """
CREATE TABLE IF NOT EXISTS apps(id TEXT PRIMARY KEY, key_hash TEXT UNIQUE);
CREATE TABLE IF NOT EXISTS app_tokens(hash TEXT PRIMARY KEY,app TEXT,scope TEXT,expires REAL);
CREATE TABLE IF NOT EXISTS sessions(hash TEXT PRIMARY KEY, app TEXT, kind TEXT, expires REAL);
CREATE TABLE IF NOT EXISTS projects(id TEXT PRIMARY KEY, app TEXT NOT NULL, name TEXT NOT NULL, created REAL);
CREATE TABLE IF NOT EXISTS presentation_versions(seq INTEGER PRIMARY KEY, project TEXT NOT NULL, job TEXT NOT NULL, status TEXT NOT NULL, created REAL NOT NULL);
CREATE INDEX IF NOT EXISTS presentation_history ON presentation_versions(project,status,seq);
CREATE TABLE IF NOT EXISTS assets(id TEXT PRIMARY KEY, project TEXT NOT NULL, name TEXT NOT NULL,
 digest TEXT NOT NULL, size INTEGER NOT NULL, media TEXT NOT NULL, UNIQUE(project,name,digest));
CREATE TABLE IF NOT EXISTS captures(id TEXT PRIMARY KEY, project TEXT NOT NULL, manifest TEXT NOT NULL, created REAL);
CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, project TEXT NOT NULL, fingerprint TEXT NOT NULL,
 spec TEXT NOT NULL, state TEXT NOT NULL, stage TEXT NOT NULL, created REAL, result TEXT, error TEXT,
 attempts INTEGER DEFAULT 0, UNIQUE(project,fingerprint));
CREATE TABLE IF NOT EXISTS job_priorities(job TEXT PRIMARY KEY, priority INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS checkpoints(job TEXT PRIMARY KEY, stage INTEGER NOT NULL, asset TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS opening_views(id TEXT PRIMARY KEY, project TEXT NOT NULL, job TEXT NOT NULL, camera TEXT NOT NULL, created REAL NOT NULL, UNIQUE(project,job,camera));
CREATE INDEX IF NOT EXISTS opening_by_job ON opening_views(project,job,created);
CREATE TABLE IF NOT EXISTS visual_reviews(id TEXT PRIMARY KEY, project TEXT NOT NULL, job TEXT NOT NULL,
 report TEXT NOT NULL, created REAL NOT NULL, UNIQUE(project,job,report));
CREATE INDEX IF NOT EXISTS job_reviews ON visual_reviews(project,job,created);
CREATE TABLE IF NOT EXISTS tickets(hash TEXT PRIMARY KEY, project TEXT, job TEXT, expires REAL);
CREATE TABLE IF NOT EXISTS audit(time REAL, app TEXT, method TEXT, route TEXT, status INTEGER);
CREATE INDEX IF NOT EXISTS audit_time ON audit(time);
CREATE INDEX IF NOT EXISTS project_assets ON assets(project);
CREATE INDEX IF NOT EXISTS queue ON jobs(state,created);
"""


def init():
    os.umask(0o077)
    for name in ("blobs", "work", "tmp", "dense-resume"):
        (ROOT / name).mkdir(mode=0o700, parents=True, exist_ok=True)
    with db() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, 1):
            raise RuntimeError("Unsupported database version")
        conn.executescript(SCHEMA)
        conn.execute("PRAGMA user_version=1")


class StoreConnection(sqlite3.Connection):
    new_blobs: list[Path]


@contextmanager
def db(write=False):
    conn = sqlite3.connect(
        ROOT / "platform.sqlite", timeout=20, factory=StoreConnection
    )
    conn.new_blobs = []
    conn.row_factory = sqlite3.Row
    try:
        if write:
            conn.execute("BEGIN IMMEDIATE")
        yield conn
        conn.commit()
    except BaseException:
        if write and conn.in_transaction:
            for path in conn.new_blobs:
                path.unlink(missing_ok=True)
        raise
    finally:
        conn.close()


def uid():
    return uuid.uuid4().hex


def digest(data):
    return hashlib.sha256(data).hexdigest()


def token():
    return secrets.token_urlsafe(32)


def hashed(key):
    return digest(key.encode())


def register(conn, project, path, name, media):
    with path.open("rb") as stream:
        checksum = hashlib.file_digest(stream, "sha256").hexdigest()
    row = conn.execute(
        "SELECT id FROM assets WHERE project=? AND name=? AND digest=?",
        (project, name, checksum),
    ).fetchone()
    if row:
        return row["id"]
    size = path.stat().st_size
    used = conn.execute(
        """SELECT coalesce(sum(size),0) FROM assets JOIN projects ON assets.project=projects.id
                        WHERE app=(SELECT app FROM projects WHERE id=?)""",
        (project,),
    ).fetchone()[0]
    if used + size > APP_QUOTA:
        raise ValueError("Project owner's storage quota exceeded")
    blob = ROOT / "blobs" / checksum
    if not blob.exists():
        os.link(path, blob)
        conn.new_blobs.append(blob)
    asset = uid()
    conn.execute(
        "INSERT INTO assets VALUES(?,?,?,?,?,?)",
        (asset, project, name, checksum, size, media),
    )
    return asset


def issue_session(conn, app, kind, lifetime):
    secret = token()
    conn.execute("DELETE FROM sessions WHERE expires<=?", (time.time(),))
    conn.execute(
        "INSERT INTO sessions VALUES(?,?,?,?)",
        (hashed(secret), app, kind, time.time() + lifetime),
    )
    return secret
