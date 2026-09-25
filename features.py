import numpy as np
from sklearn.preprocessing import scale

def normalize(X):
    x_coords = X[:, 0::2]
    y_coords = X[:, 1::2]

    # make wrist the origin (0,0)
    x_coords = x_coords - x_coords[:, 0:1]
    y_coords = y_coords - y_coords[:, 0:1]

    # distnce between points from wrist (v2 - v1)
    scale = np.max(np.sqrt(x_coords**2 + y_coords**2), axis=1, keepdims=True)

    x_coords = x_coords / scale
    y_coords = y_coords / scale

    return np.hstack((x_coords, y_coords))