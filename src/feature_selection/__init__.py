"""Original-feature groups, interactions and fold-local dimensionality reduction."""
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.feature_engineering import AccidentFeatures, INCLUDED

INTERACTIONS = {
    "weather_surface": ("Weather_conditions", "Road_surface_conditions"),
    "lighting_hour": ("Light_conditions", "daypart"),
    "age_experience": ("Age_band_of_driver", "Driving_experience"),
    "alignment_surface": ("Road_allignment", "Road_surface_conditions"),
    "vehicle_surface": ("Type_of_vehicle", "Road_surface_type"),
    "junction_lanes": ("Types_of_Junction", "Lanes_or_Medians"),
}


class GroupEncoder:
    def __init__(self, pre, interactions=False):
        self.features = AccidentFeatures(pre["placeholders"])
        self.interactions = interactions

    def prepare(self, x):
        data = self.features.transform(x)
        if self.interactions:
            for name, (left, right) in INTERACTIONS.items():
                data[name] = data[left].fillna("<missing>").astype(str) + " | " + data[right].fillna("<missing>").astype(str)
        return data

    def fit(self, x, y=None):
        self.features.fit(x)
        frame = self.prepare(x)
        self.numbers = list(frame.select_dtypes(include="number"))
        self.categories = [name for name in frame if name not in self.numbers]
        self.fill = frame[self.numbers].median().fillna(0)
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True, dtype=np.float32)
        self.encoder.fit(frame[self.categories].fillna("<missing>"))
        names = self.numbers + [name for name, levels in zip(self.categories, self.encoder.categories_) for _ in levels]
        clock = {"hour", "hour_sin", "hour_cos", "daypart"}
        self.groups = np.array(["Time" if name in clock else "Day_of_week" if name == "weekend" else
                                name.removesuffix("_status") for name in names])
        self.discrete = np.array([False] * len(self.numbers) + [True] * (len(names) - len(self.numbers)))
        return self

    def transform(self, x):
        from scipy.sparse import hstack

        frame = self.prepare(x)
        return hstack([csr_matrix(frame[self.numbers].fillna(self.fill).to_numpy(dtype=np.float32)),
                       self.encoder.transform(frame[self.categories].fillna("<missing>"))], format="csr")


class Selected:
    def __init__(self, encoder, groups, projection=None, components=36):
        self.encoder = encoder
        self.indices = np.flatnonzero(np.isin(encoder.groups, groups))
        self.projection = projection
        self.components = components

    def fit(self, x, y=None):
        if self.projection:
            matrix = self.encoder.transform(x)[:, self.indices]
            n = min(self.components, min(matrix.shape) - 1)
            if self.projection == "pca":
                self.scale = StandardScaler().fit(matrix.toarray())
                self.reduction = PCA(n_components=n, random_state=42).fit(self.scale.transform(matrix.toarray()))
            else:
                self.reduction = TruncatedSVD(n_components=n, random_state=42).fit(matrix)
        return self

    def transform(self, x):
        matrix = self.encoder.transform(x)[:, self.indices]
        if self.projection == "pca":
            return self.reduction.transform(self.scale.transform(matrix.toarray()))
        if self.projection == "svd":
            return self.reduction.transform(matrix)
        return matrix.toarray()

