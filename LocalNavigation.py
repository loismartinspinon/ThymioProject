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
CURVE_INNER_SPEED = 75               #less = turn faster (carvature radius smaller), more = turn slower (curvature radius bigger). Actually it control the speed differnence between the 2 motor speed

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

    front = max(p[1], p[2], p[3]) #Uses the sensor reading and store it in front var. We use only, the 3 sensor on thr front and not the more left and right one, it works with only the 3 of them, so we don't need the 2 frome the side. 

    # OFF: wait for an obstacle
    if mem["state"] == "OFF":

        if front > FRONT_THR: #there is an obstacle in front
            mem["side"] = (
                "left" if (p[0] + p[1]) >= (p[3] + p[4])
                else "right"
            )
            mem["state"] = "TURN" #next stat is turn because there in an obstacle in ahead

        else: #if not obstaclem, then nothing happens here
            return False, 0, 0

    side = mem["side"]

    # TURN: rotate until the obstacle disappears
    if mem["state"] == "TURN":

        if front < FRONT_CLEAR: #if nothing head 
            mem["alpha_start"] = alpha #Saves the robot's current angle relative to the target. We use this as a reference for the additional rotation.
            mem["state"] = "EXTRA" #next state is extra angle 

        else:
            return True, *_spin(side)

    # EXTRA: rotate an additional adjustable angle
    if mem["state"] == "EXTRA":

        turned_angle = abs(_angle_diff(alpha, mem["alpha_start"]))

        if turned_angle >= EXTRA_TURN_ANGLE: #Checks whether the robot has completed its additional rotation.
            mem["state"] = "CURVE" #next state is curve 

        else:
            return True, *_spin(side)

    # CURVE: follow a constant curve until aligned with target
    if mem["state"] == "CURVE":

        if abs(alpha) < ALPHA_TOL: #Checks if the robot's heading is close enough to the direction of the target, if so it stops local nav
            mem["state"] = "OFF" #return to global nav since local nav is finished
            mem["alpha_start"] = None #resets the saved angle.
            return False, 0, 0 #the 0,0 is used to stop the motor
    
        if side == "left":
            # If the obstacle was detected on the left, the robot curves to the left.
            return True, CURVE_INNER_SPEED, SPEED
    
        else:
            #If the obstacle was detected on the right, the robot curves to the right.
            return True, SPEED, CURVE_INNER_SPEED

    return False, 0, 0
