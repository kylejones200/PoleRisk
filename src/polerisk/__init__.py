"""Wood pole failure risk from structural mechanics, inspections and wind climate."""
from .calibrate import Calibration, calibrate, fit_decay, hazard_multiplier
from .decay import METHODS, DecayModel, InspectionMethod
from .decisions import Costs, Plan
from .fleet import Assessment, PoleDataError, assess, load_poles
from .hazard import WindHazard

__version__ = "2.0.0"
__all__ = ["load_poles", "assess", "calibrate", "fit_decay", "hazard_multiplier", "WindHazard",
           "Costs", "Plan", "Assessment", "Calibration", "DecayModel", "InspectionMethod",
           "METHODS", "PoleDataError"]
