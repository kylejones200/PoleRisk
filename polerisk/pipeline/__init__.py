"""Automated data ingestion pipeline."""

from .data_ingestion import DataIngestionPipeline, ScheduledIngestion

__all__ = ["DataIngestionPipeline", "ScheduledIngestion"]
