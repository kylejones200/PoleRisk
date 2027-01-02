"""
Cloud processing and storage integration for soil moisture analysis.

This module provides AWS S3 integration.
"""

from .aws_integration import AWSProcessor, S3DataManager

__all__ = [
    "AWSProcessor",
    "S3DataManager",
]
