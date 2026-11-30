import os

import numpy as np
from controller import Supervisor

from robot.actions.runner import ActionRunner
from robot.control.drive import DriveBase
from robot.control.manual import ManualOverride
from robot.localization.odometry import Odometry
from robot.localization.slam import LidarSLAM
from robot.perception.victims import VictimDetector
from robot.perception.yolo import YoloPersonCheck
from robot.sensors.imu import IMU
from robot.sensors.lidar import Lidar
from robot.utils.body import WHEEL_RADIUS
from robot.utils.debug import true_victim_positions, truth_error
from robot.utils.geometry import rotation_matrix
from robot.utils.run_log import print_status, print_summary, save_maps, start_log

LOG_EVERY = 30
MAP_SAVE_EVERY = 120.0
FINISH_WAIT = 3.0  # s: once back home and done, wait this long, then pause the simulation
SETTLE_TIME = 1.0  # s
MAP_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "maps")
LOG_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "logs")
ODOMETRY_DISTANCE_SCALE = 0.95  # calibration factor for the wheel odometry's distance
BUILDING_AREA = (-10.2, 10.2, -6.2, 6.2)  # the building's outer walls: drive outside only when there's no way inside
EXPECTED_VICTIMS = 2  # victims placed in building_site.wbt


start_log(LOG_FOLDER)

robot = Supervisor()
# physics step (16 ms)
timestep = int(robot.getBasicTimeStep())
dt = timestep / 1000.0

keyboard = robot.getKeyboard()
keyboard.enable(timestep)
manual = ManualOverride(keyboard)

wheels = DriveBase(robot, timestep)

#Turn on the front camera
camera = robot.getDevice("camera")
if camera:
    camera.enable(timestep)
    if camera.hasRecognition():
        camera.recognitionEnable(timestep)

# Pre-trained YOLO Model for Object Detection and Classification
yolo = YoloPersonCheck(camera)

# To force Display View to overlay Camera View
robot.step(timestep)

yolo.attach_display(robot.getDevice("display"))

# odom
imu = IMU(robot, timestep)
odometry = Odometry(wheel_radius=WHEEL_RADIUS, distance_scale=ODOMETRY_DISTANCE_SCALE)

# slam
lidar = Lidar(robot, timestep)
# near-field lidars, tilted down, for the ground and low obstacles close around the robot
front_lidar = Lidar(robot, timestep, "front lidar")
rear_lidar = Lidar(robot, timestep, "rear lidar")
slam = LidarSLAM()

# victims: the camera's recognition finds them
detector = VictimDetector()

# the robot's state machine: runs its actions (drive to each victim found and report it, explore until the
# whole reachable area is mapped, go home), driving with its navigator (runner.nav)
runner = ActionRunner(victims=detector)
runner.nav.costmap.preferred_area = BUILDING_AREA

# Where the victims really are (supervisor), only to check the robot's estimates in the log
TRUE_VICTIMS = true_victim_positions(robot)


def near_field_points():
    """The near-field lidars' latest sweeps together, robot frame."""
    return np.vstack([front_lidar.points(), rear_lidar.points()])


def start_pose():
    """The robot's start pose in the world: position from the supervisor, heading from the IMU."""
    x, y, z = robot.getSelf().getPosition()
    return x, y, imu.orientation()[2], z


class Run:
    """What the main loop keeps from one step to the next."""
    def __init__(self):
        self.steps = 0
        self.placed = False                 # odometry set to the start pose (once the robot has landed)
        self.next_map_save = MAP_SAVE_EVERY
        self.status = runner.status         # what the robot was doing at the last step
        self.finished_at = None             # when the robot got back home with nothing left to explore


def localize(now, settled, run):
    """Where the robot is: odometry every step, corrected by SLAM on each lidar sweep, which also goes into the
    local height map (all lidars, leveled, at the corrected pose). Returns (pose, roll, pitch)."""
    roll, pitch, _ = imu.orientation()
    pose = odometry.update(*wheels.wheel_angles(), imu.angular_velocity(), roll, pitch, dt)
    if settled and not run.placed:
        odometry.set_pose(*start_pose())
        run.placed = True
    if settled and lidar.has_new_scan():
        main_points, near_points = lidar.points(), near_field_points()
        corrected = slam.update(main_points, roll, pitch, guess=pose, extra=near_points, turn_rate=odometry.yaw_rate)
        if slam.matched:
            odometry.set_pose(corrected.x, corrected.y, corrected.theta, corrected.z)
        runner.nav.add_sweep(now, pose, np.vstack([main_points, near_points]) @ rotation_matrix(roll, pitch, 0.0).T)
    if now >= run.next_map_save:
        save_maps(MAP_FOLDER, slam, runner.nav)
        run.next_map_save += MAP_SAVE_EVERY
    return pose, roll, pitch


def look_for_victims(now, settled, pose, run):
    """The camera's recognition finds victims; YOLO runs alongside (counted only while a victim is in view)."""
    if settled and camera:
        for victim in detector.update(camera, pose):
            print(f"[VICTIM] victim {victim.number} first seen at ({victim.x:.2f}, {victim.y:.2f}), "
                  f"t={now:.1f} s{truth_error(victim, TRUE_VICTIMS)}")
    if yolo.due(run.steps):
        yolo.record(detector.in_view, yolo.draw_victim_bounding_boxes())


def choose_command(now, settled, pose, roll, pitch):
    """Where to go next, as (forward speed m/s, turn rate rad/s, positive = left). Any drive key takes control;
    with keys just released the robot holds still until ManualOverride.timeout hands it back to the robot's actions."""
    manual_command = manual.update(now)
    if manual.switched:
        wheels.reset()
        if not manual.active:
            runner.resume(now)  # the time under manual control isn't being stuck or making no progress
    if manual_command is not None:
        if settled:
            runner.nav.remember(pose)  # keep the trail while driven by hand
        return manual_command
    if settled:
        return runner.update(now, pose, roll, pitch, slam.nav_points)
    return 0.0, 0.0


def log_progress(now, pose, run):
    """The status lines every LOG_EVERY steps; each change of action; once finished, the final maps and, a moment
    later, the summary (and the simulation pauses)."""
    run.steps += 1
    if run.steps % LOG_EVERY == 0:
        print_status(runner, pose, odometry, slam, detector, yolo)
    if runner.status != run.status:  # a new action, a back-up, or finished
        wheels.reset()
        print(f"[NAV] {run.status} -> {runner.status}")
        if runner.finished:
            save_maps(MAP_FOLDER, slam, runner.nav, final=True)
            run.finished_at = now
        run.status = runner.status
    if run.finished_at is not None and now >= run.finished_at + FINISH_WAIT:
        print_summary(run.finished_at, pose, runner, detector, yolo, EXPECTED_VICTIMS,
                      lambda v: truth_error(v, TRUE_VICTIMS))
        robot.simulationSetMode(Supervisor.SIMULATION_MODE_PAUSE)
        run.finished_at = None


def main():
    run = Run()
    print("[SUCCESS] First Responder robot_controller is connected and streaming code!")
    while robot.step(timestep) != -1:
        now = robot.getTime()
        settled = now >= SETTLE_TIME
        pose, roll, pitch = localize(now, settled, run)
        look_for_victims(now, settled, pose, run)
        speed, turn = choose_command(now, settled, pose, roll, pitch)
        log_progress(now, pose, run)
        wheels.drive_with_pid(speed, turn, odometry.speed, odometry.yaw_rate, dt)


if __name__ == "__main__":
    main()
