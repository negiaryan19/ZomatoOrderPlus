"""Versioned PostgreSQL SQL migration runner with advisory locking and SHA-256 checksums."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import psycopg

from orderpulse.core.logging import get_logger
from orderpulse.persistence.errors import MigrationConflictError

_logger = get_logger("orderpulse.persistence.migrations")
_MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"
_MIGRATION_ADVISORY_LOCK_KEY = 738_412_901  # stable int64 key for OrderPulse DDL serialization


@dataclass(frozen=True)
class MigrationFile:
    """Single numbered SQL migration file."""

    version: str
    name: str
    path: Path
    checksum_sha256: str


def discover_migrations(migrations_dir: Path | None = None) -> list[MigrationFile]:
    """Return sorted numbered ``*.sql`` migrations with SHA-256 checksums."""
    root = migrations_dir or _MIGRATIONS_DIR
    files: list[MigrationFile] = []
    for path in sorted(root.glob("*.sql")):
        stem = path.stem
        parts = stem.split("_", 1)
        version = parts[0]
        name = parts[1] if len(parts) > 1 else stem
        if not version.isdigit():
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        files.append(MigrationFile(version=version, name=name, path=path, checksum_sha256=digest))
    return files


def apply_postgres_migrations(
    database_url: str,
    *,
    migrations_dir: Path | None = None,
    target_version: str | None = None,
    connect_timeout_s: float = 5.0,
) -> list[str]:
    """Apply pending SQL migrations transactionally under a PostgreSQL advisory lock.

    Args:
        database_url: PostgreSQL connection URI.
        migrations_dir: Optional directory overriding bundled ``migrations/``.
        target_version: Optional inclusive maximum version string (e.g., ``"001"``).
        connect_timeout_s: Connection timeout in seconds.

    Returns:
        List of newly applied migration version strings.
    """
    migrations = discover_migrations(migrations_dir)
    if target_version is not None:
        migrations = [m for m in migrations if int(m.version) <= int(target_version)]

    applied_now: list[str] = []
    with (
        psycopg.connect(
            database_url,
            autocommit=False,
            connect_timeout=max(1, int(connect_timeout_s)),
        ) as conn,
        conn.cursor() as cur,
    ):
        cur.execute("SELECT pg_advisory_lock(%s)", (_MIGRATION_ADVISORY_LOCK_KEY,))
        try:
            cur.execute(
                """
                    CREATE TABLE IF NOT EXISTS schema_migrations (
                        version TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        checksum_sha256 TEXT NOT NULL,
                        applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                    )
                    """
            )
            conn.commit()

            cur.execute(
                "SELECT version, checksum_sha256 FROM schema_migrations ORDER BY version ASC"
            )
            existing: dict[str, str] = {str(row[0]): str(row[1]) for row in cur.fetchall()}

            for mig in migrations:
                if mig.version in existing:
                    if existing[mig.version] != mig.checksum_sha256:
                        raise MigrationConflictError(
                            f"Migration {mig.version}_{mig.name} checksum mismatch: "
                            f"db={existing[mig.version][:12]} file={mig.checksum_sha256[:12]}"
                        )
                    continue
                sql_text = mig.path.read_text(encoding="utf-8")
                cur.execute(sql_text)
                cur.execute(
                    """
                        INSERT INTO schema_migrations (version, name, checksum_sha256)
                        VALUES (%s, %s, %s)
                        """,
                    (mig.version, mig.name, mig.checksum_sha256),
                )
                conn.commit()
                applied_now.append(mig.version)
                _logger.info(
                    "migration_applied",
                    version=mig.version,
                    name=mig.name,
                    checksum=mig.checksum_sha256[:12],
                )
        except Exception:
            conn.rollback()
            raise
        finally:
            with conn.cursor() as unlock_cur:
                unlock_cur.execute("SELECT pg_advisory_unlock(%s)", (_MIGRATION_ADVISORY_LOCK_KEY,))
                conn.commit()
    return applied_now


def get_schema_version(database_url: str, connect_timeout_s: float = 5.0) -> str | None:
    """Return latest applied migration version or ``None`` if uninitialized."""
    with (
        psycopg.connect(
            database_url,
            autocommit=True,
            connect_timeout=max(1, int(connect_timeout_s)),
        ) as conn,
        conn.cursor() as cur,
    ):
        cur.execute("SELECT to_regclass('public.schema_migrations')")
        row = cur.fetchone()
        if row is None or row[0] is None:
            return None
        cur.execute("SELECT version FROM schema_migrations ORDER BY version DESC LIMIT 1")
        ver_row = cur.fetchone()
        return str(ver_row[0]) if ver_row is not None else None
