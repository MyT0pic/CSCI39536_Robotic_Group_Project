import math

import numpy as np


def rotation_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """3x3 rotation for roll about x, then pitch about y, then yaw about z."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def cell_centers(cells, first, cell_size: float) -> np.ndarray:
    """World (x, y) of grid cells' centers, for a grid whose cell (0, 0) is world cell first (cells world-aligned:
    world cell k spans k to k + 1 cell_size). cells: (..., 2); the result has the same shape."""
    return (np.asarray(cells) + np.asarray(first) + 0.5) * cell_size


def all_cell_centers(shape, first, cell_size: float) -> np.ndarray:
    """World (x, y) of the centers of every cell of a grid of shape, (rows, cols, 2) (see cell_centers)."""
    return cell_centers(np.indices(shape).transpose(1, 2, 0), first, cell_size)


def to_world(pose, points: np.ndarray) -> np.ndarray:
    """(N, 2) points in the robot's frame (x forward, y left) to world (x, y), for a pose with x, y and theta."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    return np.column_stack([pose.x + c * points[:, 0] - s * points[:, 1], pose.y + s * points[:, 0] + c * points[:, 1]])


def to_robot(pose, points: np.ndarray) -> np.ndarray:
    """(N, 2) world (x, y) points to the robot's frame (x forward, y left), for a pose with x, y and theta."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    c, s = math.cos(pose.theta), math.sin(pose.theta)
    dx, dy = points[:, 0] - pose.x, points[:, 1] - pose.y
    return np.column_stack([c * dx + s * dy, -s * dx + c * dy])


def transform_points(points: np.ndarray, rotation: np.ndarray, translation) -> np.ndarray:
    """Rotate then move (N, 3) points."""
    return points @ rotation.T + np.asarray(translation, dtype=float)


def voxel_keys(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """One integer per voxel_size cube that each point falls in (cubes up to about 1 million apart per axis)."""
    cells = np.floor(points / voxel_size).astype(np.int64) + (1 << 20)
    return (cells[:, 0] << 42) | (cells[:, 1] << 21) | cells[:, 2]


def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    """Keep one point (the average) per voxel_size cube, to thin out a cloud."""
    if len(points) == 0:
        return points
    _, inverse, counts = np.unique(voxel_keys(points, voxel_size), return_inverse=True, return_counts=True)
    sums = np.column_stack([np.bincount(inverse, weights=points[:, k], minlength=len(counts)) for k in range(3)])
    return sums / counts[:, None]
