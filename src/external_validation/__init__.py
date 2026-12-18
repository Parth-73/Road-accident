"""Conservative harmonization of source assessment fields and documented injury labels."""
import numpy as np
import pandas as pd

from src.feature_engineering import WEEKDAYS, canonical, parse_hour, positive_count

UK_SEVERITY = {3: 0, 2: 1, 1: 2}
UK_FIELDS = {
    "light": ("light_conditions", {1: "daylight", 4: "lit_dark", 5: "unlit_dark", 6: "unlit_dark"}),
    "weather": ("weather_conditions", {1: "normal", 2: "rain", 3: "snow", 4: "normal", 5: "rain",
                                      6: "snow", 7: "fog", 8: "other"}),
    "surface": ("road_surface_conditions", {1: "dry", 2: "wet", 3: "snow", 5: "flood"}),
    "weekday": ("day_of_week", dict(zip(range(1, 8), WEEKDAYS[-1:] + WEEKDAYS[:-1]))),
}
RTA_FIELDS = {
    "light": ("Light_conditions", {"daylight": "daylight", "darkness - lights lit": "lit_dark",
                                   "darkness - lights unlit": "unlit_dark", "darkness - no lighting": "unlit_dark"}),
    "weather": ("Weather_conditions", {"normal": "normal", "cloudy": "normal", "windy": "normal",
                                        "raining": "rain", "raining and windy": "rain", "snow": "snow",
                                        "fog or mist": "fog", "other": "other"}),
    "surface": ("Road_surface_conditions", {"dry": "dry", "wet or damp": "wet", "snow": "snow",
                                             "flood over 3cm. deep": "flood"}),
    "weekday": ("Day_of_week", {key: key for key in WEEKDAYS}),
}


def harmonize(frame, uk=False):
    """Map only shared pre-outcome inputs; route unknown codes to missing."""
    fields = UK_FIELDS if uk else RTA_FIELDS
    out = pd.DataFrame(index=frame.index)
    for key, (column, mapping) in fields.items():
        series = frame[column] if uk else canonical(frame[column])
        out[key] = series.map(mapping).astype(object)
    clock = frame["time"].str.cat(pd.Series(":00", index=frame.index)) if uk else frame["Time"]
    hour = parse_hour(clock)
    out["hour_sin"] = np.sin(2*np.pi*hour/24)
    out["hour_cos"] = np.cos(2*np.pi*hour/24)
    out["vehicles"] = positive_count(frame["number_of_vehicles" if uk else "Number_of_vehicles_involved"])
    return out

