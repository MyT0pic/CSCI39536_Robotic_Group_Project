"""Recovery: what the robot does when driving goes wrong.

Recovery backs off at once when the robot tips, and asks the RecoveryLadder what to try when it's stuck. It does
the quick moves (backing up, forgetting its own marks) itself. Giving up an action and finishing are left to the
action runner.

The ladder watches two things:
- Stuck (not moving for patience s, or driving forward without moving): climb one rung.

    BACK_UP, BACK_UP   mark the spot in front and reverse
    FORGET             forget its own marks nearby
    GIVE_UP            give up the action

  Topping out max_tops times in one spot: FINISH. Back to the bottom with a new action, or after real progress.
- Moving but not getting closer for goal_patience s (e.g. a frontier that keeps moving back): GIVE_UP at once.
"""
import math
from collections import deque
from typing import Optional, Sequence, Tuple

import numpy as np

from robot.navigation.planner import path_length
from robot.utils.body import HALF_LENGTH, HALF_WIDTH
from robot.utils.geometry import to_robot, to_world
from robot.utils.types import Command, Point, Pose

BACK_UP, FORGET, GIVE_UP, FINISH = "BACK_UP", "FORGET", "GIVE_UP", "FINISH"
Step = Tuple[str, str]  # (what to do, why)


class RecoveryLadder:
    rungs = (BACK_UP, BACK_UP, FORGET, GIVE_UP)
    # Settings (m and s)
    progress_distance = 0.3    # moving or getting closer this much is progress
    patience = 6.0             # no progress this long: climb
    goal_patience = 12.0       # moving but not closer this long: give up
    recovered_distance = 1.0   # this much closer since the last climb: back to the bottom
    jam_time = 3.0             # driving forward this long ...
    jam_distance = 0.1         # ... without moving this far: climb at once
    max_tops = 3               # topping out this many times ...
    top_spot = 0.5             # ... this close together: FINISH

    def __init__(self):
        self.rung = 0                 # the next rung
        self.steps = 0                # for the log
        self._motion = deque()        # (time, x, y, commanded speed)
        self._best_left = math.inf    # shortest path left seen so far
        self._climb_left = math.inf   # path left at the last climb
        self._progress_time = 0.0     # last moved or got closer
        self._closer_time = 0.0       # last got closer
        self._anchor: Optional[Point] = None  # where it last moved from
        self._top: Optional[Point] = None     # where it last topped out
        self._tops = 0

    def reset(self, time: float) -> None:
        """Start again from the bottom (new action)."""
        self.rung = 0
        self._best_left = self._climb_left = math.inf
        self._progress_time = self._closer_time = time
        self._anchor = None
        self._motion.clear()

    def pause(self, time: float) -> None:
        """Don't count the time until now (e.g. a back-up); keep the rung."""
        self._progress_time = self._closer_time = time
        self._motion.clear()

    def check(self, time: float, pose: Pose, speed: float, remaining: Sequence[Point]) -> Optional[Step]:
        """Watch one step. Returns a step to take, or None."""
        self._watch_progress(time, pose, remaining)
        self._motion.append((time, pose.x, pose.y, speed))
        while self._motion and self._motion[0][0] < time - self.jam_time:
            self._motion.popleft()
        if self._jammed(time):
            return self.climb(time, pose, "stuck")
        if time - self._progress_time > self.patience:
            return self.climb(time, pose, "no progress")
        if len(remaining) >= 2 and time - self._closer_time > self.goal_patience:
            self._closer_time = time
            self.steps += 1
            return GIVE_UP, "not getting closer"
        return None

    def climb(self, time: float, pose: Pose, reason: str, at_least: Optional[str] = None) -> Step:
        """Climb one rung (or straight to at_least) and return what to do."""
        if at_least is not None:
            self.rung = max(self.rung, self.rungs.index(at_least))
        if self.rung >= len(self.rungs):
            self.rung = len(self.rungs) - 1
        step = self.rungs[self.rung]
        self.rung += 1
        self.steps += 1
        if self.rung >= len(self.rungs):  # topped out: start over, or finish if it keeps happening here
            self.rung = 0
            here = (pose.x, pose.y)
            same = self._top is not None and math.dist(here, self._top) < self.top_spot
            self._tops = self._tops + 1 if same else 1
            self._top = here
            if self._tops >= self.max_tops:
                step = FINISH
        self._climb_left = self._best_left
        self._progress_time = self._closer_time = time
        self._anchor = (pose.x, pose.y)
        self._motion.clear()
        return step, reason

    def _watch_progress(self, time: float, pose: Pose, remaining: Sequence[Point]) -> None:
        if len(remaining) >= 2:
            left = path_length(remaining)
            if left < self._best_left - self.progress_distance:
                self._best_left = left
                self._progress_time = self._closer_time = time
                if left < self._climb_left - self.recovered_distance:
                    self.rung = 0
        if self._anchor is None or math.dist((pose.x, pose.y), self._anchor) > self.progress_distance:
            self._anchor = (pose.x, pose.y)
            self._progress_time = time

    def _jammed(self, time: float) -> bool:
        """Driving forward for jam_time without moving jam_distance."""
        if not self._motion or self._motion[0][0] > time - self.jam_time + 0.1:
            return False
        if any(speed <= 0.05 for _, _, _, speed in self._motion):
            return False
        _, x0, y0, _ = self._motion[0]
        _, x1, y1, _ = self._motion[-1]
        return math.hypot(x1 - x0, y1 - y0) < self.jam_distance


class Recovery:
    """Does tipping, back-ups and forgetting; hands GIVE_UP and FINISH to the action runner."""
    max_tilt = math.radians(18)  # back off at this tilt
    back_up_time = 1.5           # s
    back_up_speed = 0.2          # m/s
    rear_clearance = 0.3         # m: don't reverse into something this close behind
    front_marks = ((0.4, 0.0), (0.3, 0.2), (0.3, -0.2))  # robot frame: marked as bumped when backing up
    unbox_radius = 1.0           # m: forget marks this close
    min_reachable = 200          # fewer reachable cells: boxed in ...
    boxed_time = 3.0             # ... for this long: forget marks

    def __init__(self, costmap, height_map):
        self.costmap = costmap
        self.height_map = height_map
        self.ladder = RecoveryLadder()
        self.reason = ""             # why it's backing up
        self.stuck_events = 0
        self.tilt_events = 0
        self.forgot_marks = 0
        self._back_until: Optional[float] = None
        self._boxed_since: Optional[float] = None

    @property
    def backing_up(self) -> bool:
        return self._back_until is not None

    def reset(self, time: float) -> None:
        """Start the ladder again from the bottom."""
        self.ladder.reset(time)

    def move(self, time: float, pose: Pose) -> Optional[Command]:
        """The back-up command, or None once it's over."""
        if self._back_until is None:
            return None
        if time >= self._back_until:
            self._back_until = None
            self.ladder.pause(time)
            return None
        return (-self.back_up_speed if self._clear_behind(pose) else 0.0), 0.0

    def check(self, time: float, pose: Pose, roll: float, pitch: float, speed: float,
              remaining: Sequence[Point]) -> Optional[Step]:
        """Watch one step of driving. Tipping backs up at once; otherwise ask the ladder. Returns the step taken."""
        if max(abs(roll), abs(pitch)) > self.max_tilt and speed > 0:
            self.tilt_events += 1
            self._back_up(time, pose, "tilting")
            return BACK_UP, "tilting"
        step = self.ladder.check(time, pose, speed, remaining)
        return self._do(time, pose, step) if step is not None else None

    def boxed_in(self, time: float, pose: Pose, reachable_cells: int) -> Tuple[bool, Optional[Step]]:
        """Whether the robot is boxed in, and the step taken if that has lasted (forget its marks)."""
        if reachable_cells >= self.min_reachable:
            self._boxed_since = None
            return False, None
        if self._boxed_since is None:
            self._boxed_since = time
        elif time - self._boxed_since >= self.boxed_time:
            self._boxed_since = None
            return True, self._do(time, pose, self.ladder.climb(time, pose, "boxed in", at_least=FORGET))
        return True, None

    def _do(self, time: float, pose: Pose, step: Step) -> Step:
        action, reason = step
        if reason == "stuck":
            self.stuck_events += 1
        if action == BACK_UP:
            self._back_up(time, pose, reason)
        elif action == FORGET:  # walls stay; real rubble is seen again within a few sweeps
            self.costmap.forget_near(pose.x, pose.y, self.unbox_radius)
            self.height_map.forget_near(pose.x, pose.y, self.unbox_radius)
            self.forgot_marks += 1
        return step

    def _back_up(self, time: float, pose: Pose, reason: str) -> None:
        """Mark the front as bumped and start backing up."""
        # mark the whole front, not just the middle: the trouble is often under one front wheel
        self.costmap.add_bumped(to_world(pose, np.array(self.front_marks)), time)
        self.reason = reason
        self._back_until = time + self.back_up_time
        self.ladder.pause(time)

    def _clear_behind(self, pose: Pose) -> bool:
        """Whether nothing tall and no hazard is right behind the robot (otherwise it waits instead of reversing)."""
        world = self.height_map.obstacles(min_rise=self.costmap.tall_height)
        if not self.costmap.in_hazard(pose.x, pose.y):
            world = np.vstack([world, self.costmap.hazard_points()])
        if len(world) == 0:
            return True
        p = to_robot(pose, world)
        behind = ((p[:, 0] < -HALF_LENGTH + 0.05) & (p[:, 0] > -HALF_LENGTH - self.rear_clearance) &
                  (np.abs(p[:, 1]) < HALF_WIDTH + 0.05))
        return not behind.any()
