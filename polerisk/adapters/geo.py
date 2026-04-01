"""
Adapter for geopandas integration.

This module provides conversion from Polars to geopandas GeoDataFrame.
All geopandas usage should go through this module.
"""

try:
    import geopandas as gpd
    from shapely.geometry import Point
    GEOPANDAS_AVAILABLE = True
except ImportError:
    GEOPANDAS_AVAILABLE = False
    gpd = None
    Point = None

import polars as pl
from typing import Optional, List


def to_geopandas(
    df: pl.DataFrame,
    lat_col: str = "latitude",
    lon_col: str = "longitude",
    crs: str = "EPSG:4326",
) -> "gpd.GeoDataFrame":
    """
    Convert Polars DataFrame to geopandas GeoDataFrame.
    
    Creates Point geometries from latitude/longitude columns.
    
    Args:
        df: Polars DataFrame with lat/lon columns
        lat_col: Name of latitude column
        lon_col: Name of longitude column
        crs: Coordinate reference system (default: EPSG:4326 for WGS84)
        
    Returns:
        geopandas GeoDataFrame
        
    Raises:
        ImportError: if geopandas is not installed
    """
    if not GEOPANDAS_AVAILABLE:
        raise ImportError(
            "geopandas is required for geospatial operations. "
            "Install with: pip install polerisk[geo]"
        )
    
    # Convert to pandas first (geopandas requires pandas)
    import pandas as pd
    pdf = df.to_pandas()
    
    # Create Point geometries
    geometry = [Point(lon, lat) for lon, lat in zip(pdf[lon_col], pdf[lat_col])]
    
    # Create GeoDataFrame
    gdf = gpd.GeoDataFrame(pdf, geometry=geometry, crs=crs)
    
    return gdf


__all__ = ["to_geopandas", "GEOPANDAS_AVAILABLE"]

