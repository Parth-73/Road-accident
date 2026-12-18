"""Outcome-independent feature masks and explicit missing indicators."""
import numpy as np
from src.feature_engineering import INCLUDED

GROUPS = {
    "driver": ["Age_band_of_driver", "Sex_of_driver", "Educational_level", "Vehicle_driver_relation", "Driving_experience"],
    "vehicle": ["Type_of_vehicle", "Owner_of_vehicle", "Service_year_of_vehicle", "Number_of_vehicles_involved"],
    "environment": ["Light_conditions", "Weather_conditions", "Road_surface_conditions"],
    "road": ["Area_accident_occured", "Lanes_or_Medians", "Road_allignment", "Types_of_Junction", "Road_surface_type"],
    "time": ["Time", "Day_of_week"],
}


def mask(frame, seed, rate=None, groups=(), correlated=False):
    """Generate the mask from input shape and seed, independently of severity."""
    rng = np.random.default_rng(seed)
    out = frame.copy()
    if rate is not None:
        pattern = rng.random((len(out), len(INCLUDED))) < rate
        out[INCLUDED] = out[INCLUDED].mask(pattern)
    columns = sorted({column for group in groups for column in GROUPS[group]})
    if columns:
        out[columns] = out[columns].mask(np.repeat((rng.random(len(out)) < .5)[:, None], len(columns), axis=1)) if correlated else np.nan
    return out

