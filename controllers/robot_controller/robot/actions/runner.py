"""ActionRunner: the robot's state machine. It runs one action at a time.

Each step the running action steps and acts. About once a second (or sooner when navigation asks) it picks the
first action, by priority, that has something to do; that one takes over unless the running one can't be
interrupted. To add a job, write an action (see base.py) and add it to the list in __init__.
"""
from typing import Callable, List, Optional

import numpy as np

from robot.actions.base import Action, FailedActions
from robot.actions.hazards import DriveToFire
from robot.actions.navigation import DriveHome, DriveToFrontier, DriveToVictim
from robot.navigation.navigator import Navigator
from robot.navigation.recovery import FINISH, GIVE_UP, Step
from robot.utils.types import Cell, Command, Point, Pose


class ActionRunner:
    replan_every = 1.0         # s between plans

    def __init__(self, victims=None, hazards=None):
        """victims: the VictimDetector, or None. hazards: the HazardDetector, or None."""
        self.failed = FailedActions()          # targets that failed
        self.nav = Navigator(self.failed)      # driving
        self.victims = victims
        self.hazards = hazards
        # Everything the robot can do, by priority
        self.actions = sorted((DriveToVictim, DriveToFire, DriveToFrontier, DriveHome),
                              key=lambda action: action.priority)

        self.current: Optional[Action] = None  # the running action
        self.finished = False
        self._idle_since: Optional[float] = None
        self._next_plan = 0.0

    # ------------------------------------------------------------------ public
    @property
    def status(self) -> str:
        """The running action's name, "BackUp (why)", "Finished" or "Idle"."""
        if self.finished:
            return "Finished"
        if self.nav.recovery.backing_up:
            return f"BackUp ({self.nav.recovery.reason})"
        return self.current.name if self.current is not None else "Idle"

    @property
    def goal(self) -> Optional[Point]:
        """Where the running action heads, or None."""
        return self.current.point if self.current is not None else None

    @property
    def path(self) -> List[Point]:
        return self.nav.path

    def update(self, time: float, pose: Pose, roll: float, pitch: float,
               map_points: Callable[[], np.ndarray]) -> Command:
        """One step; returns the wheel command (speed m/s, turn rate rad/s). map_points: SLAM's map, read when
        planning."""
        self.nav.remember(pose)
        if self.finished:
            return 0.0, 0.0
        if self.nav.recovery.backing_up:  # a back-up keeps the wheels until it's over
            command = self.nav.recovery.move(time, pose)
            if command is not None:
                return command
            self._next_plan = time
        if self.current is not None:
            command = self.current.step(self, time, pose)  # done, holding still, or handing over?
            if command is not None or self.finished:
                return command or (0.0, 0.0)
        interruptible = self.current is None or self.current.interruptible
        # early plans only for a running action (idle, there's no path to finish or block)
        due = time >= self._next_plan or (self.current is not None and self.nav.wants_plan(time, pose))
        if interruptible and due:
            self._plan(time, pose, map_points)
        if self.finished or self.current is None:
            return self.nav.hold()
        return self.current.act(self, time, pose, roll, pitch)

    def resume(self, time: float) -> None:
        """Take over again (after manual control, or standing still on purpose): restart recovery, plan now."""
        self.nav.recovery.reset(time)
        self._next_plan = time

    def idle_for(self, time: float) -> float:
        """How long (s) nothing has had anything to do."""
        return 0.0 if self._idle_since is None else time - self._idle_since

    # ------------------------------------------------------------------ for the actions
    def run(self, action: Action, time: float, raw: List[Cell] = (), keep: bool = False, new_target: bool = True,
            tolerance: Optional[float] = None) -> None:
        """Start action, driving along the grid path raw (none: stand still). See Navigator.set_path."""
        self.current = action
        self._idle_since = None
        self.nav.set_path(time, list(raw), keep, new_target, tolerance)

    def switch_to(self, action: Action) -> None:
        """Start action now, with no path (e.g. a follow-up that stands still)."""
        self.current = action
        self.nav.stop()

    def clear_action(self) -> None:
        self.current = None
        self.nav.stop()

    def finish(self) -> None:
        """Stop for good."""
        self.finished = True
        self.clear_action()

    def after_recovery(self, time: float, step: Optional[Step]) -> None:
        """Handle what recovery decided: give up the action, or finish. Then plan again."""
        if step is None:
            return
        action, reason = step
        if action == GIVE_UP and self.current is not None:
            self.current.fail(self, time, reason)
        elif action == FINISH:  # stuck in one spot for good
            self.finish()
        self._next_plan = time

    # ------------------------------------------------------------------ planning
    def _plan(self, time: float, pose: Pose, map_points: Callable[[], np.ndarray]) -> None:
        """Update the maps and start the first action, by priority, that has something to do."""
        self._next_plan = time + self.replan_every
        people = [(v.x, v.y) for v in self.victims.victims] if self.victims is not None else []
        search, step = self.nav.update_maps(time, pose, map_points, people)
        self.after_recovery(time, step)
        if search is None or self.finished:
            return
        for action in self.actions:
            if action.begin(self, time, pose, search):
                return
        if self._idle_since is None:
            self._idle_since = time
        self.clear_action()
