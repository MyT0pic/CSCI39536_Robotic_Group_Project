"""Ground truth from the supervisor, only to check the robot's own estimates in the log (never used to drive)."""
import math
from typing import List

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


def truth_error(victim, true_victims: List[Point]) -> str:
    """How far the victim estimate is from the nearest real victim, as a log suffix ("" without ground truth)."""
    if not true_victims:
        return ""
    error = min(math.dist((victim.x, victim.y), p) for p in true_victims)
    return f" [{error:.2f} m from the real victim]"
