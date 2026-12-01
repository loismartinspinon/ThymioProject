
import math

TURN_SPEED = 100
FRONT_THR = 1000
ALPHA_TOL = math.radians(15)

def new_local_nav_memory():
    return {
        "state": "OFF",
        "side": "left"
    }


def local_nav_step(p, mem, alpha):

    front = max(p[1], p[2], p[3])

    # OFF: wait for an obstacle
    if mem["state"] == "OFF":

        if front > FRONT_THR:
            # Choose a direction to turn
            mem["side"] = (
                "left" if p[0] <= p[4] else "right"
            )
            mem["state"] = "TURN"

        else:
            return False, 0, 0

    # TURN: rotate until aligned with the objective
    if mem["state"] == "TURN":

        if abs(alpha) < ALPHA_TOL:
            mem["state"] = "OFF"
            return False, 0, 0

        if mem["side"] == "left":
            return True, -TURN_SPEED, TURN_SPEED
        else:
            return True, TURN_SPEED, -TURN_SPEED

    return False, 0, 0
