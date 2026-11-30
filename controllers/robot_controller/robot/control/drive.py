"""The Pioneer's wheels: motors, encoders, and the speed and turn-rate PIDs that drive them."""
from typing import List, Tuple

from robot.control.pid import PIDController
from robot.utils.body import TRACK_WIDTH, WHEEL_RADIUS
from robot.utils.numeric import clamp


class DriveBase:
    left_wheel_names = ["front left wheel", "back left wheel"]
    right_wheel_names = ["front right wheel", "back right wheel"]
    left_encoder_names = ["front left wheel sensor", "back left wheel sensor"]
    right_encoder_names = ["front right wheel sensor", "back right wheel sensor"]
    forward_gains = (0.3, 3.0)   # (kp, ki): m/s in, rad/s out
    angular_gains = (1.0, 36.0)  # (kp, ki): rad/s in, rad/s out
    skid_turn_factor = 1.0

    def __init__(self, robot, timestep: int):
        self.robot = robot
        self.timestep = timestep
        self.left_wheels = self._get_wheels(self.left_wheel_names)
        self.right_wheels = self._get_wheels(self.right_wheel_names)
        self.left_encoders = self._get_encoders(self.left_encoder_names)
        self.right_encoders = self._get_encoders(self.right_encoder_names)
        self.motor_limit = self.left_wheels[0].getMaxVelocity()  # rad/s, the wheel motors' top speed
        limits = (-self.motor_limit, self.motor_limit)
        self.forward_pid = PIDController(kp=self.forward_gains[0], ki=self.forward_gains[1], output_limits=limits)
        self.angular_pid = PIDController(kp=self.angular_gains[0], ki=self.angular_gains[1], output_limits=limits)

    def _get_wheels(self, names: List[str]) -> list:
        """The wheel motors, in velocity mode, stopped."""
        wheels = []
        for name in names:
            wheel = self.robot.getDevice(name)
            wheel.setPosition(float("inf"))
            wheel.setVelocity(0.0)
            wheels.append(wheel)
        return wheels

    def _get_encoders(self, names: List[str]) -> list:
        """The wheel encoders, enabled."""
        encoders = []
        for name in names:
            encoder = self.robot.getDevice(name)
            encoder.enable(self.timestep)
            encoders.append(encoder)
        return encoders

    @staticmethod
    def _average_position(encoders) -> float:
        """Mean angle (rad) of the encoders."""
        return sum(encoder.getValue() for encoder in encoders) / len(encoders)

    def wheel_angles(self) -> Tuple[float, float]:
        """(left, right) wheel angle (rad), each the mean of that side's encoders."""
        return self._average_position(self.left_encoders), self._average_position(self.right_encoders)

    def reset(self) -> None:
        """Clear both PIDs (on a change of who is driving, or of what the robot is doing)."""
        self.forward_pid.reset()
        self.angular_pid.reset()

    def drive(self, left: float, right: float) -> None:
        """Set the left and right wheel velocities (rad/s)."""
        for wheel in self.left_wheels:
            wheel.setVelocity(left)
        for wheel in self.right_wheels:
            wheel.setVelocity(right)

    def drive_with_pid(self, target_speed: float, target_turn_rate: float, measured_speed: float,
                       measured_turn_rate: float, dt: float) -> None:
        """Run the speed and turn-rate PIDs and set the wheel velocities."""
        forward = self.forward_pid.update(measured_speed, dt, setpoint=target_speed,
                                          feedforward=target_speed / WHEEL_RADIUS)
        turn = self.angular_pid.update(measured_turn_rate, dt, setpoint=target_turn_rate,
                                       feedforward=self.skid_turn_factor * target_turn_rate * TRACK_WIDTH
                                       / (2 * WHEEL_RADIUS))
        limits = (-self.motor_limit, self.motor_limit)
        self.drive(clamp(forward - turn, limits), clamp(forward + turn, limits))
