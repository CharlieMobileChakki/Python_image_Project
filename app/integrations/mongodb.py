"""Manage one MongoDB client per FastAPI worker."""
from contextlib import asynccontextmanager
import logging
import os

from pymongo import AsyncMongoClient
from pymongo.errors import PyMongoError

logger = logging.getLogger(__name__)


def mongodb_environment() -> str:
    return os.getenv("MONGODB_ENVIRONMENT", "development").strip().lower()


@asynccontextmanager
async def database_connection():
    environment = mongodb_environment()
    if environment == "disabled":
        yield None
        return
    if environment not in {"development", "production"}:
        raise ValueError("Invalid MONGODB_ENVIRONMENT")
    uri = os.getenv(f"MONGODB_URI_{environment.upper()}", "").strip()
    if not uri:
        logger.warning("MongoDB URI missing for %s", environment)
        yield None
        return

    client = None
    try:
        try:
            client = AsyncMongoClient(uri, serverSelectionTimeoutMS=8000, connectTimeoutMS=5000)
            database = client.get_default_database()
            await database.command("ping")
            logger.info("Connected to %s MongoDB", environment)
        except (PyMongoError, ValueError) as exc:
            logger.warning("%s MongoDB unavailable (%s)", environment, type(exc).__name__)
            database = None
        yield database
    finally:
        if client is not None:
            await client.close()
