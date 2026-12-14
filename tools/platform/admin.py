"""Local operator tools. Run on the processing host under the service account."""

import argparse
import hashlib
import shutil
import sqlite3
import time
from pathlib import Path

from . import store


def main():
    p = argparse.ArgumentParser()
    subs = p.add_subparsers(dest="command", required=True)
    create = subs.add_parser("create-app")
    create.add_argument("name")
    create.add_argument("keyfile", type=Path)
    login = subs.add_parser("login-code")
    login.add_argument("name", default="operator", nargs="?")
    backup = subs.add_parser("backup")
    backup.add_argument("destination", type=Path)
    restore = subs.add_parser("restore")
    restore.add_argument("snapshot", type=Path)
    restore.add_argument("destination", type=Path)
    scoped = subs.add_parser("issue-token")
    scoped.add_argument("name")
    scoped.add_argument("keyfile", type=Path)
    scoped.add_argument("--scope", choices=("read", "write"), default="read")
    scoped.add_argument(
        "--days", type=int, choices=range(1, 91), metavar="1..90", default=7
    )
    args = p.parse_args()
    store.init()
    if args.command == "restore":
        if not (args.snapshot / "COMPLETE").is_file():
            p.error("Snapshot is incomplete")
        args.destination.mkdir(mode=0o700, parents=True, exist_ok=False)
        database = args.destination / "platform.sqlite"
        shutil.copyfile(args.snapshot / "platform.sqlite", database)
        blobs = args.destination / "blobs"
        blobs.mkdir()
        with sqlite3.connect(database) as conn:
            if conn.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
                raise ValueError("Invalid database")
            for (sha,) in conn.execute("SELECT DISTINCT digest FROM assets"):
                if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                    raise ValueError("Invalid digest")
                target = blobs / sha
                shutil.copyfile(args.snapshot / "blobs" / sha, target)
                with target.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                        raise ValueError("Restored digest mismatch")
            for table in ["sessions", "tickets", "app_tokens"]:
                conn.execute(f"DELETE FROM {table}")
            conn.execute(
                "UPDATE jobs SET state='queued',stage='restored' WHERE state='running'"
            )
        (args.destination / "RESTORED").touch()
        return
    if args.command == "backup":
        if args.destination.resolve().is_relative_to(store.ROOT):
            p.error("Choose a separate backup directory")
        args.destination.mkdir(mode=0o700, parents=True, exist_ok=False)
        target = args.destination / "platform.sqlite"
        with store.db() as conn, sqlite3.connect(target) as copy:
            conn.backup(copy)
            dest = args.destination / "blobs"
            dest.mkdir()
            for (sha,) in copy.execute("SELECT DISTINCT digest FROM assets"):
                out = dest / sha
                shutil.copyfile(store.ROOT / "blobs" / sha, out)
                with out.open("rb") as f:
                    if hashlib.file_digest(f, "sha256").hexdigest() != sha:
                        raise ValueError("Backup digest mismatch")
        (args.destination / "COMPLETE").touch()
        return
    with store.db(True) as conn:
        if args.command == "create-app":
            secret = store.token()
            conn.execute(
                "INSERT INTO apps VALUES(?,?)", (args.name, store.hashed(secret))
            )
            with args.keyfile.open("x") as f:
                f.write(secret + "\n")
        else:
            if not conn.execute(
                "SELECT 1 FROM apps WHERE id=?", (args.name,)
            ).fetchone():
                p.error("Unknown application")
            if args.command == "issue-token":
                key = store.token()
                conn.execute(
                    "INSERT INTO app_tokens VALUES(?,?,?,?)",
                    (
                        store.hashed(key),
                        args.name,
                        args.scope,
                        time.time() + 86400 * args.days,
                    ),
                )
                with args.keyfile.open("x") as f:
                    f.write(key + "\n")
            else:
                print(store.issue_session(conn, args.name, "code", 300))


if __name__ == "__main__":
    main()
