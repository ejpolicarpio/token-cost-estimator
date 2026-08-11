"""Fixtures for tests that talk to a real Postgres.

Each test runs inside a transaction that is rolled back afterwards, so tests
share one database without sharing state and nothing needs cleaning between
them.
"""

import pytest
import pytest_asyncio
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.configuration import Settings
from src.databases.session import create_database_engine
from src.models import tables  # noqa: F401  (registers the tables)
from src.models.base import BaseModel


@pytest.fixture(scope="session")
def db_settings() -> Settings:
    """Always a database of its own, never the one the app uses.

    These tests drop every table on setup. Pointing them at the development
    database deletes real data, so the isolation is enforced here rather than
    left to whoever runs the command.
    """
    base = Settings(ENVIRONMENT="local")

    return base.model_copy(update={"POSTGRESQL_DB": f"{base.POSTGRESQL_DB}_test"})


async def ensure_database_exists(settings: Settings) -> None:
    """CREATE DATABASE cannot run inside a transaction, hence AUTOCOMMIT."""
    admin = settings.model_copy(update={"POSTGRESQL_DB": "postgres"})
    engine = create_async_engine(admin.POSTGRESQL_URI, isolation_level="AUTOCOMMIT")

    try:
        async with engine.connect() as connection:
            exists = await connection.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": settings.POSTGRESQL_DB},
            )

            if not exists:
                await connection.execute(
                    text(f'CREATE DATABASE "{settings.POSTGRESQL_DB}"')
                )
    finally:
        await engine.dispose()


# loop_scope="session": the engine holds a pool bound to the loop it was
# created on, so tests must run on that loop or inherit a closed one.
@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def engine(db_settings: Settings):
    try:
        await ensure_database_exists(db_settings)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Postgres not reachable at {db_settings.POSTGRESQL_URI}: {exc}")

    engine = create_database_engine(db_settings)

    # Built from the models rather than by running migrations, so a broken
    # migration fails its own test instead of every test.
    async with engine.begin() as connection:
        await connection.run_sync(BaseModel.metadata.drop_all)
        await connection.run_sync(BaseModel.metadata.create_all)

    yield engine

    await engine.dispose()


@pytest_asyncio.fixture(loop_scope="session")
async def connection(engine):
    """One connection per test, in a transaction that never commits.

    Everything the test does lands inside it -- including code that commits,
    which SQLAlchemy turns into a savepoint -- so the rollback at the end
    leaves the database as it was found.
    """
    connection = await engine.connect()
    transaction = await connection.begin()

    try:
        yield connection
    finally:
        if transaction.is_active:
            await transaction.rollback()
        await connection.close()


@pytest_asyncio.fixture(loop_scope="session")
async def session_factory(connection) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(bind=connection, expire_on_commit=False)
