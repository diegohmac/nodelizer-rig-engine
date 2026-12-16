"""Apply the affine captured during a model's preprocessing to arrays of points."""
import numpy as np


def transform(points, matrix):
    return points @ matrix[:3, :3].T + matrix[:3, 3]


def to_read(points, read_to_model):
    return transform(points, np.linalg.inv(read_to_model.astype(np.float64)))
