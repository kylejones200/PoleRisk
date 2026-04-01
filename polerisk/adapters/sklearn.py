"""
Adapter for scikit-learn integration.

This module provides functions to convert Polars DataFrames to numpy arrays
for use with scikit-learn. Never imports pandas.
"""

import polars as pl
import numpy as np
from typing import List, Tuple, Optional


def to_sklearn(
    df: pl.DataFrame,
    feature_cols: List[str],
    target_col: Optional[str] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Convert Polars DataFrame to numpy arrays for scikit-learn.
    
    Args:
        df: Polars DataFrame
        feature_cols: List of column names to use as features
        target_col: Optional column name to use as target (y)
        
    Returns:
        Tuple of (X, y) where:
        - X: numpy array of shape (n_samples, n_features)
        - y: numpy array of shape (n_samples,) or None if target_col not provided
    """
    X = df.select(feature_cols).to_numpy()
    
    if target_col is not None:
        y = df.select(target_col).to_numpy().ravel()
        return X, y
    
    return X, None


def from_sklearn(
    predictions: np.ndarray,
    index: Optional[pl.Series] = None,
) -> pl.DataFrame:
    """
    Convert scikit-learn predictions back to Polars DataFrame.
    
    Args:
        predictions: numpy array of predictions from sklearn model
        index: Optional Polars Series to use as index/row identifiers
        
    Returns:
        Polars DataFrame with predictions
    """
    if predictions.ndim == 1:
        result = pl.DataFrame({"prediction": predictions})
    else:
        # Multi-column predictions
        cols = {f"prediction_{i}": predictions[:, i] for i in range(predictions.shape[1])}
        result = pl.DataFrame(cols)
    
    if index is not None:
        result = result.with_columns(index.alias("index"))
    
    return result


__all__ = ["to_sklearn", "from_sklearn"]

