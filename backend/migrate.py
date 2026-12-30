"""Apply the versioned initial MySQL schema migration."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re

from sqlalchemy import create_engine, text

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_FILE = ROOT / "backend/schema.mysql.sql"
VERSION = "001_initial_schema"


def migration_statements(schema: str) -> list[str]:
    statements = []
    for raw_statement in schema.split(";"):
        statement = "\n".join(
            line for line in raw_statement.splitlines()
            if not line.lstrip().startswith("--")
        ).strip()
        if not statement:
            continue
        if not statement.startswith("CREATE TABLE "):
            raise ValueError("Initial schema migration contains an unsupported SQL statement")
        statements.append(re.sub(r"^CREATE TABLE ", "CREATE TABLE IF NOT EXISTS ", statement, count=1))
    if not statements:
        raise ValueError("Initial schema migration is empty")
    return statements


def migrate(database_url: str) -> bool:
    schema = SCHEMA_FILE.read_text(encoding="utf-8")
    checksum = hashlib.sha256(schema.encode("utf-8")).hexdigest()
    statements = migration_statements(schema)
    engine = create_engine(database_url, pool_pre_ping=True)
    try:
        with engine.begin() as connection:
            connection.exec_driver_sql("""
                CREATE TABLE IF NOT EXISTS cropcast_schema_migrations (
                    version VARCHAR(64) PRIMARY KEY,
                    checksum CHAR(64) NOT NULL,
                    applied_at DATETIME(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6)
                )
            """)
            applied_checksum = connection.execute(
                text("SELECT checksum FROM cropcast_schema_migrations WHERE version = :version"),
                {"version": VERSION},
            ).scalar_one_or_none()
            if applied_checksum is not None:
                if applied_checksum != checksum:
                    raise RuntimeError(f"Applied migration {VERSION} differs from the checked-in schema")
                return False

            for statement in statements:
                connection.exec_driver_sql(statement)
            connection.execute(
                text("INSERT INTO cropcast_schema_migrations (version, checksum) VALUES (:version, :checksum)"),
                {"version": VERSION, "checksum": checksum},
            )
        return True
    finally:
        engine.dispose()


def main() -> None:
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        raise SystemExit("Set DATABASE_URL to a MySQL database before applying migrations")
    applied = migrate(database_url)
    print(f"{'Applied' if applied else 'Already applied'} schema migration {VERSION}.")


if __name__ == "__main__":
    main()
