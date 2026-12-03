"""
Motion controller 
"""

import time
import numpy as np
from tdmclient import ClientAsync

from Filtering import wrap_to_pi   # angle brought back into ]-pi, pi] (replaces normalize)

# =============================================================================
# Parameters to calibrate
# =============================================================================

speed_forward = 150
v_forward = 4.833            # cm/s at speed_forward

k_rho, k_alpha, k_beta = 0.6, 0.9, 0.0 #0.6/0.9
assert k_rho > 0 and k_beta <= 0 and k_alpha - k_rho > 0

v_max = 4.0
w_max = 0.7
motor_max = 255
l = 11.1 / 2
speed_factor = speed_forward / v_forward
dt = 0

# ---------- Format of theta0 given by the vision (TO CHECK) ----------
THETA_IN_DEGREES = False     # True if theta0 is in degrees
THETA_CONVENTION = "math"    # "math"  : 0 = +x axis, counter-clockwise positive (standard)
                             # "robot" : 0 = +y axis, clockwise positive (as in this code)

client = ClientAsync()

# =============================================================================
# Useful functions
# =============================================================================

def convert_theta(theta):
    """Converts the received theta0 to the robot convention (0 = +y, clockwise)."""
    if THETA_IN_DEGREES:
        theta = np.radians(theta)
    if THETA_CONVENTION == "math":
        theta = np.pi / 2 - theta
    return wrap_to_pi(theta)


def angle_to_target(pos, target):
    dx = target[0] - pos[0]
    dy = target[1] - pos[1]
    return np.arctan2(dx, dy)

async def set_motors(node, left, right):
    await node.set_variables({
        "motor.left.target": [int(left)],
        "motor.right.target": [int(right)],
    })

# =============================================================================
# Moves
# =============================================================================

def astolfi_controller(x, y, theta, goal): # Astolfi controller
    delta_x = goal[0] - x
    delta_y = goal[1] - y

    rho = np.hypot(delta_x, delta_y)
    alpha = wrap_to_pi(-theta + np.arctan2(delta_y, delta_x))
    beta = wrap_to_pi(-theta - alpha)

    v = k_rho * rho * max(0.0, np.cos(alpha))    # slow down when not facing the goal
    w = k_alpha * alpha + k_beta * beta
    return v, w

def v_w_to_motors(v, w): # Converts v (linear speed) and w (angular speed) into motor speeds
    v = np.clip(v, -v_max, v_max)
    w = np.clip(w, -w_max, w_max)

    v_right = v + l * w      # cm/s
    v_left = v - l * w

    speed_right = np.clip(v_right * speed_factor, -motor_max, motor_max)
    speed_left = np.clip(v_left * speed_factor, -motor_max, motor_max)
    return speed_left, speed_right

def run(x, y, theta, goal):
    v, w = astolfi_controller(x, y, theta, goal)
    left_speed, right_speed = v_w_to_motors(v, w)

    return left_speed, right_speed

async def open_node():
    node = await client.wait_for_node()
    await node.lock()
    return node     