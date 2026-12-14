"""Constants shared by the model builder, the environment and the expert."""
import numpy as np

ARM_JOINTS = [f"joint_{i}" for i in range(1, 7)]
ARM_ACTUATORS = [f"act_{j}" for j in ARM_JOINTS]
GRIPPER_ACTUATOR = "gripper/fingers_actuator"
TCP_SITE = "gripper/pinch"          # point between the finger pads (Menagerie)
FLANGE_SITE = "flange"

# From dsr_description2/urdf/a0912.white.urdf (effort [Nm], velocity [rad/s]).
URDF_EFFORT = np.array([411, 411, 194, 50, 50, 50], dtype=float)
URDF_VELOCITY = np.array([3.1416, 3.1416, 3.1416, 6.2832, 6.2832, 6.2832])

# Position-servo gains for the simulated joint controller (see DECISIONS.md D4).
ARM_KP = np.array([4000, 4000, 2500, 800, 800, 400], dtype=float)
ARM_ARMATURE = np.array([0.5, 0.5, 0.3, 0.1, 0.1, 0.05])
ARM_DAMPING = np.array([5.0, 5.0, 3.0, 1.0, 1.0, 0.5])

# Tool pointing straight down, elbow up, in front of the robot (deg).
HOME_DEG = np.array([0.0, 0.0, 90.0, 0.0, 90.0, 0.0])
HOME = np.deg2rad(HOME_DEG)

GRIPPER_OPEN = 0.0      # ctrl value, Menagerie convention: 0 = open, 255 = closed
GRIPPER_CLOSED = 255.0
