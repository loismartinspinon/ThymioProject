"""
Filtering: estimation of the Thymio pose (x, y, theta).

- odometry(): pose predicted from the wheel speeds
- kalman():   prediction with the odometry, then correction with the camera pose
- wrap_to_pi(): angle brought back into ]-pi, pi] (also used by MotionController)
"""

#Importation 
import math
import numpy as np
# @ is the matrix multiplication, .T is the transpose, * multiplies elements one by one (element-wise multiplication), and + is the addition
from math import sin, cos, atan2

#Global variable addapted form barth values in the motion controleur files 
ROT_SPEED_TO_M_PER_S = 0.0003222  
# ROT_SPEED_TO_M_PER_S = (4.833 / 150) / 100 (cm/s to m/s), where 4.833 is 'v_forward = 4.833 cm/s at speed_forward' and the 150 is from speed_forward = 150, from motion controler file
WHEEL_BASE = 0.111                
# WHEEL_BASE = 2 * (11.1 / 2) / 100 (half wheelbase to full distance, cm to m), where 11.1 is l = 11.1 / 2 from motion controler file


# constants, to tune
SIGMA_D2 = 0.000245      # Amount of uncertainty added per meter travelled (position)
SIGMA_TH2 = 0.00334     # Amount of uncertainty added per radian turned (angle)
Q_MIN = 1e-5         # Minimum uncertainty added at each prediction step
R = np.diag([1.86e-07, 1.11e-06, 0.000579])  # Camera measurement variance: 5 mm standard deviation in X and Y, and about 3.14 degrees in theta
H = np.eye(3)        # Measurement matrix: the camera directly measures X, Y and theta


def wrap_to_pi(a): #This function keeps an angle between -pi and +pi
    return atan2(sin(a), cos(a))


def odometry(rot_speed_left_motor, rot_speed_right_motor, X_position, Y_position, angle_position_rad, delta_time):
    
#rot_speed_left_motor, rot_speed_right_motor are the values that we want the robot to go to, they are not the measured ones, it is not the best way to do so (better would be to use the measured one because of inacuracy like slipping, but it is sufficient)
    
    #Linear speed
    linear_speed_left = rot_speed_left_motor * ROT_SPEED_TO_M_PER_S
    linear_speed_right = rot_speed_right_motor * ROT_SPEED_TO_M_PER_S
    linear_speed = (linear_speed_right + linear_speed_left) / 2 
    
    #Angular speed
    angular_speed = (linear_speed_right - linear_speed_left) / WHEEL_BASE  # rad/s

    angle_mid = angle_position_rad + angular_speed * delta_time / 2 #middle point to make an etimation of 2 segment sketch in the slides
     
    X_new = X_position + linear_speed * math.cos(angle_mid) * delta_time
    Y_new = Y_position + linear_speed * math.sin(angle_mid) * delta_time
    angle_new = angle_position_rad + angular_speed * delta_time

    return X_new, Y_new, angle_new # return the odometry prediction



"""
Kalman variable : 
state	Current estimated position and orientation (X, Y, θ).
P : Uncertainty of the current estimate. Is updated at every loop iteration
Q : Uncertainty added by the robot's movement.
R : Uncertainty of the camera measurements.
F : Describes how errors in the previous estimate affect the new estimate.
K : Determines how much importance is given to the camera measurement.
H : Connects the estimated state to the camera measurement.
"""

def kalman(state, P, speed_left, speed_right, dt, camera_pose):

    # ---------- PREDICTION ----------

    # Get the current estimated position and orientation
    X, Y, theta = state

    # Predict the new robot pose using odometry function and the motor speed commands (not measured)
    state_pred = np.array(odometry(speed_left, speed_right, X, Y, theta, dt))

    # Keep the predicted orientation between -pi and +pi
    state_pred[2] = wrap_to_pi(state_pred[2])

    # Calculate the robot's linear and angular speeds
    v = (speed_right + speed_left) * ROT_SPEED_TO_M_PER_S / 2
    omega = (speed_right - speed_left) * ROT_SPEED_TO_M_PER_S / WHEEL_BASE

    # Estimate the orientation halfway through the time interval
    theta_mid = theta + omega * dt / 2

    # F: describes how uncertainty in the previous pose affects the predicted pose
    F = np.array([[1, 0, -v * sin(theta_mid) * dt],
                  [0, 1,  v * cos(theta_mid) * dt],
                  [0, 0,  1]])

    # Q: represents the additional uncertainty caused by the robot's movement
    # The uncertainty increases with the distance travelled and the angle turned
    q_xy = SIGMA_D2 * abs(v * dt) + Q_MIN
    q_th = SIGMA_TH2 * abs(omega * dt) + Q_MIN
    Q = np.diag([q_xy, q_xy, q_th])

    # Update the uncertainty of the predicted pose using F and Q
    P_pred = F @ P @ F.T + Q

    # If no camera measurement is available, keep the odometry prediction
    # and its updated uncertainty
    if camera_pose is None:
        return state_pred, P_pred

    # ---------- UPDATE ----------
    
    #The innovation is the difference between what the camera measures and what the Kalman filter predicted
    # Calculate the difference between the camera measurement and the predicted pose
    innovation = camera_pose - H @ state_pred

    # Correct the angle difference to avoid errors around -pi and +pi
    innovation[2] = wrap_to_pi(innovation[2])

    # S: uncertainty of the difference between the camera measurement and prediction
    S = H @ P_pred @ H.T + R

    # K: Kalman gain, determines how much the camera measurement influences the estimate
    K = P_pred @ H.T @ np.linalg.inv(S)

    # Correct the predicted pose using the camera measurement and the Kalman gain
    state_new = state_pred + K @ innovation

    # Keep the corrected orientation between -pi and +pi
    state_new[2] = wrap_to_pi(state_new[2])

    # Update the uncertainty after taking the camera measurement into account
    P_new = (np.eye(3) - K @ H) @ P_pred

    # Return the corrected pose and its uncertainty
    return state_new, P_new
"""
Explenation of the covariance matrix P: 

P = [P_xx, P_xy, P_xtheta
    P_yx, P_yy, P_ytheta
    P_thetax, P_thetay, P_thetatheta]

Let's take P[0,2], the covariance between X and θ. It tells us whether errors in the estimated X position tend to be related to errors in the estimated orientation.
- Positive covariance: errors in X and θ tend to vary in the same direction.
- Negative covariance: errors in X and θ tend to vary in opposite directions.
- Zero covariance: no linear relationship between their errors.
"""

# Share of the camera in the next Kalman correction (Kalman gain K): 1 = camera only, 0 = odometry only.
# The camera updates in main are done with dt = 0 (no motion), so P_pred = P + Q_MIN.
# Returns (position x/y, theta)
def camera_weight(P):
    P_pred = P + Q_MIN * np.eye(3)
    K = P_pred @ H.T @ np.linalg.inv(H @ P_pred @ H.T + R)
    return float(np.mean(np.diag(K)[:2])), float(K[2, 2])
