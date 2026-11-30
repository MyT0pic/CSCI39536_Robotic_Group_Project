"""Victims: finding them with the camera's Recognition node.

The victims are Webots Pedestrian models (model "pedestrian"). The camera's Recognition node reports each one
it can see, with its position relative to the camera (x forward, y left, in metres). VictimDetector turns that
into a world position with the robot's SLAM pose and remembers each victim. Driving up to them and reporting
them is done by the DriveToVictim and StopNearVictim actions (robot/actions/navigation.py).
"""
import math
from dataclasses import dataclass
from typing import Callable, List, Optional

from robot.utils.body import CAMERA_FORWARD
from robot.utils.geometry import to_world

SAME_VICTIM = 1.5       # m: sightings closer than this are the same victim
VICTIM_MODEL = "pedestrian"


@dataclass
class Victim:
    number: int
    x: float
    y: float
    sightings: int = 1
    reported: bool = False


class VictimDetector:
    def __init__(self):
        self.victims: List[Victim] = []
        self.in_view = 0  # victims the camera sees right now

    def update(self, camera, pose) -> List[Victim]:
        """Read the camera's recognised objects; returns the victims seen for the first time."""
        new = []
        self.in_view = 0
        for obj in camera.getRecognitionObjects():
            if obj.getModel() != VICTIM_MODEL:
                continue
            self.in_view += 1
            position = obj.getPosition()
            fx, fy = position[0] + CAMERA_FORWARD, position[1]            # robot frame
            wx, wy = (float(v) for v in to_world(pose, [fx, fy])[0])  # world frame
            victim = self._match(wx, wy)
            if victim is None:
                victim = Victim(len(self.victims) + 1, wx, wy)
                self.victims.append(victim)
                new.append(victim)
            else:
                # running average, so the estimate settles as the robot sees it from more places
                victim.sightings += 1
                k = 1.0 / min(victim.sightings, 20)
                victim.x += k * (wx - victim.x)
                victim.y += k * (wy - victim.y)
        return new

    def nearest_unreported(self, pose, available: Optional[Callable[[Victim], bool]] = None) -> Optional[Victim]:
        """The closest victim not yet reported (and available, if given: e.g. not waiting to be retried), or None."""
        candidates = [v for v in self.victims if not v.reported and (available is None or available(v))]
        return min(candidates, key=lambda v: math.hypot(v.x - pose.x, v.y - pose.y), default=None)

    def _match(self, x: float, y: float) -> Optional[Victim]:
        """The nearest known victim within SAME_VICTIM, or None."""
        nearest = min(self.victims, key=lambda v: math.hypot(v.x - x, v.y - y), default=None)
        if nearest is not None and math.hypot(nearest.x - x, nearest.y - y) < SAME_VICTIM:
            return nearest
        return None

