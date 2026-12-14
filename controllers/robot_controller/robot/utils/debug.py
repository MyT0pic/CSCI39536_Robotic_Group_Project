"""Ground truth from the supervisor, only to check the robot's own estimates in the log (never used to drive)."""
import math
from typing import Dict, List

from robot.utils.types import Point


def true_victim_positions(robot) -> List[Point]:
    """Where the victims really are (supervisor), only to check the robot's estimates in the log."""
    children = robot.getRoot().getField("children")
    found = []
    for i in range(children.getCount()):
        node = children.getMFNode(i)
        if node.getTypeName() == "Pedestrian":
            x, y, _ = node.getPosition()
            found.append((x, y))
    return found


# The hazards in building_site.wbt by node name, and the kind (robot/perception/hazards.py) each should be found as
HAZARD_NODES = {"flood_water": "water", "burning_chemical_pool": "oil", "toxic_spill": "chemical",
                "acid_spill": "acid", "fire_1": "fire", "fire_2": "fire"}


def true_hazard_positions(robot) -> Dict[str, List[Point]]:
    """Where the hazards of each kind really are (supervisor), only to check the robot's estimates in the log."""
    children = robot.getRoot().getField("children")
    found = {}
    for i in range(children.getCount()):
        node = children.getMFNode(i)
        name = node.getField("name")
        kind = HAZARD_NODES.get(name.getSFString()) if name is not None else None
        if kind is not None:
            x, y, _ = node.getPosition()
            found.setdefault(kind, []).append((x, y))
    return found


def truth_error(estimate, true_points: List[Point], what: str = "victim") -> str:
    """How far an estimate (with x and y) is from the nearest real one, as a log suffix ("" without ground truth)."""
    if not true_points:
        return ""
    error = min(math.dist((estimate.x, estimate.y), p) for p in true_points)
    return f" [{error:.2f} m from the real {what}]"
