"""
LOCAL NAVIGATION – OBSTACLE AVOIDANCE

When the Thymio detects an obstacle in front of it, it switchesfrom global navigation to local navigation.

When the robot senses on obstacle, it turns until its front sensors no longer detect
the obstacle. It then performs an additional rotation by a predefined angle to create enough clearance. Next, the robot follows a curved trajectory to go around the obstacle.

During this movement, it continuously checks its heading relative to the final target. When the angle is within the predefined tolerance (ALPHA_TOL), local navigation stops and global navigation takes over again to reach the destination.
"""

import math

#Mouvement parameters
SPEED = 150        #speed forward
TURN_SPEED = 100   #turning speed

#Sensor parameters
FRONT_THR = 800    #Threshold above which it is considered to be an ostacle
FRONT_CLEAR = 300  #Threshold aduner which the sensor consider there is not an ostacle

#angle parameter
ALPHA_TOL = math.radians(20) #tolerence for the allignment with the target goal

# Trajectory parameters during avoidance
EXTRA_TURN_ANGLE = math.radians(12)  #how much more to I turn after not sensing the obstacle
CURVE_INNER_SPEED = 75               #less = turn faster (carvature radius smaller), more = turn slower (curvature radius bigger)

#MEMORY OF LOCAL NAVIGATION
def new_local_nav_memory():
    return {
        "state": "OFF",
        "side": None,
        "alpha_start": None
    }

#"state": "OFF"	Local navigation is initially inactive.
#"side": None	No obstacle avoidance direction has been chosen yet (left or right).
#"alpha_start": None	No starting angle has been recorded yet.


def _spin(side):
    # Object on the left -> turn right, and otherwise
    return (TURN_SPEED, -TURN_SPEED) if side == "left" else (-TURN_SPEED, TURN_SPEED)


def _angle_diff(a, b):
    # Difference between two angles, taking angle wrapping into account
    return (a - b + math.pi) % (2 * math.pi) - math.pi


def local_nav_step(p, mem, alpha):

    front = max(p[1], p[2], p[3])

    # OFF: wait for an obstacle
    if mem["state"] == "OFF":

        if front > FRONT_THR:
            mem["side"] = (
                "left" if (p[0] + p[1]) >= (p[3] + p[4])
                else "right"
            )
            mem["state"] = "TURN"

        else:
            return False, 0, 0

    side = mem["side"]

    # TURN: rotate until the obstacle disappears
    if mem["state"] == "TURN":

        if front < FRONT_CLEAR:
            mem["alpha_start"] = alpha
            mem["state"] = "EXTRA"

        else:
            return True, *_spin(side)

    # EXTRA: rotate an additional adjustable angle
    if mem["state"] == "EXTRA":

        turned_angle = abs(
            _angle_diff(alpha, mem["alpha_start"])
        )

        if turned_angle >= EXTRA_TURN_ANGLE:
            mem["state"] = "CURVE"

        else:
            return True, *_spin(side)

    # CURVE: follow a constant curve until aligned with target
    if mem["state"] == "CURVE":

        if abs(alpha) < ALPHA_TOL:
            mem["state"] = "OFF"
            mem["alpha_start"] = None
            return False, 0, 0
    
        if side == "left":
            # Curve back to the left
            return True, CURVE_INNER_SPEED, SPEED
    
        else:
            # Curve back to the right
            return True, SPEED, CURVE_INNER_SPEED

    return False, 0, 0
