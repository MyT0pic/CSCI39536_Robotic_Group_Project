"""Run output: the log file next to the Webots console, and the status and summary lines."""
import datetime
import math
import os
import sys


class _Tee:
    """Print to the Webots console and to a log file at the same time."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def start_log(folder: str):
    """Send everything printed to the console and to logs/run_<date>_<time>.txt as well; returns the log file."""
    os.makedirs(folder, exist_ok=True)
    log_file = open(os.path.join(folder, datetime.datetime.now().strftime("run_%Y%m%d_%H%M%S.txt")), "w", buffering=1)
    sys.stdout = _Tee(sys.stdout, log_file)
    return log_file


def print_status(runner, pose, odometry, slam, detector, yolo, hazards) -> None:
    """The periodic status lines: navigation, pose, SLAM, victims and hazards."""
    nav = runner.nav
    costmap, recovery = nav.costmap, nav.recovery
    goal = f"({runner.goal[0]:.1f}, {runner.goal[1]:.1f})" if runner.goal else "none"
    failures = ", ".join(f"{reason} {n}" for reason, n in runner.failed.reasons.items()) or "none"
    print(f"{runner.status} goal={goal} frontiers={nav.frontiers.count} "
          f"failed_targets={len(runner.failed.attempts)} failures=({failures}) "
          f"obstacle_replans={nav.obstacle_replans}")
    print(f"  recovery steps={recovery.ladder.steps} stuck={recovery.stuck_events} tipping={recovery.tilt_events} "
          f"forgot_marks={recovery.forgot_marks}")
    print(f"  obstacles nearby={len(nav.height_map.obstacles())} "
          f"rocks={len(costmap.obstacle_points(bumped=False, tall=False))} "
          f"bumped={len(costmap.obstacle_points(rocks=False, tall=False))}")
    print(f"  pose x={pose.x:.2f} y={pose.y:.2f} z={pose.z:.2f} heading={pose.theta:.2f} "
          f"speed={odometry.speed:.2f} turn={odometry.yaw_rate:.2f}")
    print(f"  slam {'LOST' if slam.lost else 'matched' if slam.matched else 'NOT matched'} "
          f"fit={slam.fitness:.2f} rmse={slam.rmse:.3f} keyframes={len(slam.keyframes)} "
          f"relocalized={slam.relocalizations}")

    reported = sum(v.reported for v in detector.victims)
    print(f"  victims seen={len(detector.victims)} reported={reported} in_view={detector.in_view} "
          f"yolo={yolo.hits}/{yolo.checks}")
    found = ", ".join(f"{h.kind} {h.number}" for h in hazards.hazards) or "none"
    print(f"  hazards found=({found}) in_view=({', '.join(sorted(hazards.in_view)) or 'none'})")


def print_summary(finished_at: float, pose, runner, detector, yolo, expected_victims: int, truth_error, hazards,
                  hazard_error) -> None:
    """The end-of-run summary: victims reported and hazards found, how far off each estimate was, and where the robot
    stopped."""
    reported = sum(v.reported for v in detector.victims)
    print(f"[SUMMARY] t={finished_at:.1f} s, victims reported {reported} of {expected_victims}, "
          f"seen {len(detector.victims)}, YOLO agreed {yolo.hits}/{yolo.checks}, "
          f"recovery steps {runner.nav.recovery.ladder.steps}, tipping {runner.nav.recovery.tilt_events}")
    for v in detector.victims:
        print(f"[SUMMARY] victim {v.number}: ({v.x:.2f}, {v.y:.2f}){truth_error(v)} "
              f"{'reached' if v.reported else 'seen, not reached'}")
    for h in hazards.hazards:
        print(f"[SUMMARY] hazard {h.number}: {h.kind} at ({h.x:.2f}, {h.y:.2f}), {h.area:.1f} m^2 seen{hazard_error(h)}")

    if runner.nav.home is not None and math.dist((pose.x, pose.y), runner.nav.home) < 0.5:
        print(f"[DONE] Back home and finished exploring at {finished_at:.1f} s; pausing the simulation.")
    else:
        print(f"[DONE] Stopped at ({pose.x:.2f}, {pose.y:.2f}), couldn't get further, at {finished_at:.1f} s; "
              f"pausing the simulation.")
