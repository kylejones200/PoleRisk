"""
polerisk - Predictive utility pole failure analysis and maintenance
optimization platform

A comprehensive platform for assessing utility pole health, predicting failures,
and optimizing maintenance schedules. Includes soil moisture analysis, risk scoring,
failure mode modeling, and economic lifecycle accounting.
"""

__version__ = "1.1.1"
__author__ = "Kyle T. Jones"
__email__ = "kyletjones@gmail.com"

# Main package imports - expose key functionality at top level
from .pole_health.assessment import PoleHealthAssessment, SoilConditionAnalyzer
from .pole_health.risk_scoring import PoleRiskScorer, MaintenanceScheduler
from .pole_health.pole_data import PoleInfo, SoilSample, PoleHealthMetrics
from .io import load_table
from ._types import Frame, LFrame

# Public API function for data loading
def load_data(path_or_obj) -> LFrame:
    """
    Load data from a file path or object into a Polars LazyFrame.
    
    This is the primary entry point for loading data into polerisk.
    All internal code uses Polars LazyFrames for efficient processing.
    
    Args:
        path_or_obj: File path (str or Path) or existing Polars frame
        
    Returns:
        LazyFrame ready for transformations
        
    Examples:
        >>> poles = polerisk.load_data('pole_inventory.csv')
        >>> # poles is a LazyFrame - use .collect() to materialize
        >>> poles_df = poles.collect()
    """
    return load_table(path_or_obj)

__all__ = [
    "__version__",
    "__author__",
    "__email__",
    "PoleHealthAssessment",
    "SoilConditionAnalyzer",
    "PoleRiskScorer",
    "MaintenanceScheduler",
    "PoleInfo",
    "SoilSample",
    "PoleHealthMetrics",
    "load_data",
    "Frame",
    "LFrame",
]
