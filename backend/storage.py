import json
import logging
import os
from functools import lru_cache

from sqlalchemy import create_engine, MetaData, Table, Column, Integer, String, DateTime, JSON, func
from sqlalchemy.exc import SQLAlchemyError

metadata = MetaData()
prediction_events = Table(
    "prediction_events", metadata,
    Column("id", Integer, primary_key=True),
    Column("kind", String(32), nullable=False, index=True),
    Column("source_mode", String(24), nullable=False),
    Column("result", JSON, nullable=False),
    Column("created_at", DateTime, server_default=func.now(), nullable=False, index=True),
)
logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def engine_for(url: str):
    return create_engine(url, pool_pre_ping=True)


def init_store():
    if url := os.environ.get("DATABASE_URL"):
        metadata.create_all(engine_for(url))


def audit(kind: str, result: dict) -> None:
    event = {"kind": kind, "source_mode": result["source_mode"]}
    logger.info("prediction %s", json.dumps(event))
    if url := os.environ.get("DATABASE_URL"):
        try:
            with engine_for(url).begin() as connection:
                connection.execute(prediction_events.insert().values(**event, result=result))
        except SQLAlchemyError as error:
            logger.error("Prediction audit insert failed (%s)", type(error).__name__)
