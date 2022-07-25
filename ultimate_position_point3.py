#! /usr/bin/env python3

import os
import time
import cv2
import math
import torch
import warnings
import numpy as np
from cv_bridge import CvBridge
from pyquaternion import Quaternion as PyQuaternion
from pyquaternion import Quaternion
import json
import copy
import sys
import time

# import the custom packages
#import lib.my_utils as my_utils
from orientation.model import Orientation
from ultimate_vision.msg import customMsg as message


# import the necessary ROS packages
import rospy
import message_filters
from sensor_msgs.msg import Image
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import Pose, Point

import gazebo_msgs.msg
from std_msgs.msg import Float64 

from sensor_msgs.msg import Image, CameraInfo
from gazebo_msgs.srv import GetModelState


PKG_PATH = os.path.dirname(os.path.abspath(__file__))

global camera_matrix
global dist_coeffs

attuale = 0


MODELS = [
    "X1-Y1-Z2",
    "X1-Y2-Z1",
    "X1-Y2-Z2",
    "X1-Y2-Z2-CHAMFER",  # ------------------------------
    "X1-Y2-Z2-TWINFILLET",
    "X1-Y3-Z2",  # this   5 
    "X1-Y3-Z2-FILLET",  # -------------------------
    "X1-Y4-Z1",
    "X1-Y4-Z2",  # this    8
    "X2-Y2-Z2",
    "X2-Y2-Z2-FILLET"]  # ---------------------------

POSES = ["U", "D", "N", "S", "E", "W"]

size0 = [0.03100000135600567, 0.03100000135600567, 0.03100000135600567, 0.03100000135600567, 0.03100000135600567,
         0.03100000135600567, 0.03100000135600567, 0.03100000135600567, 0.03100000135600567, 0.06300000101327896, 0.06300000101327896]
size1 = [0.03100000135600567, 0.06300000101327896, 0.06300000101327896, 0.06300000101327896, 0.06300000101327896,
         0.0950000062584877, 0.0950000062584877, 0.12700000405311584, 0.12700000405311584, 0.06300000101327896, 0.06300000101327896]
size2 = [0.05700000375509262, 0.03800000250339508, 0.05700000375509262, 0.05700000375509262, 0.05700000375509262,
         0.05700000375509262, 0.05700000375509262, 0.03800000250339508, 0.05700000375509262, 0.05700000375509262, 0.05700000375509262]



def camera_callback(image_color, image_depth):

    global attuale

    previsioni_classi = ['0','0','0','0','0','0','0','0','0','0','0','0']
    previsioni_orientamento = ['0','0','0','0','0','0','0','0','0','0','0','0']
    riordinati = ['0','0','0','0','0','0','0','0','0','0','0','0']
    output0 = message()
    output0.type = -1
    output1 = message()
    output1.type = -1
    output2 = message()
    output2.type = -1
    output3 = message()
    output3.type = -1
    output4 = message()
    output4.type = -1
    output5 = message()
    output5.type = -1
    output6 = message()
    output6.type = -1
    output7 = message()
    output7.type = -1
    output8 = message()
    output8.type = -1
    output9 = message()
    output9.type = -1
    output10 = message()
    output10.type = -1
    output11 = message()
    output11.type = -1

    global image_view
    image_color = CvBridge().imgmsg_to_cv2(image_color, "bgr8")
    depth = CvBridge().imgmsg_to_cv2(image_depth, "32FC1")

    # Convert depth map to rgb grayscale
    image_depth = -depth + depth.max()
    image_depth *= 255 / 0.20
    image_depth = cv2.cvtColor(image_depth, cv2.COLOR_GRAY2RGB)
    gray = image_depth

    output = message()

    res = yolo(image_depth).pandas()
    for x1, y1, x2, y2, clss_conf, clss_id, clss_nm in res.xyxy[0].to_numpy()[:, :7]:
        if clss_conf < 0.65:
            continue

        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        # crop the depth image from the bounding box
        depth_crop = depth[y1:y2, x1:x2]


        depth_max = depth_crop.max()
        depth_min = depth_crop.min()


## TRY TO AVOID DISTORTION
        # Find the contour of the object
        thresh = depth_max - 0.025  # 0.025

        contour = np.where(depth_crop < thresh, 255,
                           0).astype(np.uint8).squeeze()
        contour, _ = cv2.findContours(
            contour, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        if len(contour) == 0:
            print("Error in the contour\n")

        # largest contour
        contour = contour[np.argmax([len(x) for x in contour], axis=0)]

        # find the smallest rotated rectangle that contains the contour
        poligon = cv2.minAreaRect(contour)

##########################################################################################################################################################################################################################



 # Find the contour of the object
        thresh = depth_max - 0.005  # 0.025


#########################FIND RECT WITH THE MIN AREA####################################################

        contour = np.where(depth_crop < thresh, 255,
                           0).astype(np.uint8).squeeze()
        contour, _ = cv2.findContours(
            contour, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        if len(contour) == 0:
            print("Error in the contour\n")

        # largest contour
        contour = contour[np.argmax([len(x) for x in contour], axis=0)]

        # find the smallest rotated rectangle that contains the contour
        rect = cv2.minAreaRect(contour)

        angleOK = rect[2]
        # print("ANGLE: ", angleOK)
        M = cv2.getRotationMatrix2D(rect[0], angleOK, 1)

        # pad the image to make it square
        h, w = depth_crop.shape
        pad = np.abs(h - w)
        if h > w:
            depth_crop = np.pad(depth_crop, ((0, 0), (0, pad)),
                                mode="constant", constant_values=depth_max)
        else:
            depth_crop = np.pad(depth_crop, ((0, pad), (0, 0)),
                                mode="constant", constant_values=depth_max)

        # rotate the depth by the angle
        crop = cv2.warpAffine(
            depth_crop,
            M,
            (depth_crop.shape[1], depth_crop.shape[0]),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=float(depth_max))

        box = cv2.boxPoints(rect)
        pts = np.int0(cv2.transform(np.array([box]), M))[0]
        pts[pts < 0] = 0

        crop = crop[pts[1][1]:pts[0][1], pts[1][0]:pts[2][0]]

        # normalization
        crop -= depth_min
        crop /= depth_max - depth_min

        depth_crop = crop

########################################################################## END MIN AREA RECT #########################################

        # if depth_crop is None:  # Object was not found
        #     continue

        # Resize the cropped depth image to a 32x32 image
        depth_crop = cv2.resize(depth_crop, (32, 32),
                                interpolation=cv2.INTER_NEAREST)
        depth_crop = np.expand_dims(depth_crop, axis=(0, 3))

    ##############################################################################################################################################################################################################################


########################## CUSTOM CNN ###################################

        pred = custom_cnn(torch.from_numpy(depth_crop)).squeeze()
        clss = pred.argmax(dim=0, keepdim=True).flatten().cpu().item()
        conf = pred[clss].cpu().item()
        pose_id = clss
        pose_conf = conf

########################## CUSTOM CNN ###################################

        # model_size = model_info["size"]  # Andrà tolto perchè harcodato

        model_height = depth_max - depth_min
        # print("MAX: ", depth_crop_max)
        # print("MIN: ", depth_crop_min)
        # print("model_height: ", model_height)
        # print("model_size: ", model_size[0])

        if pose_id == 0:  # up
            axis = 2
        elif pose_id == 1:  # down
            axis = 2
        else:
            if model_height < size0[clss_id] + 0.005:
                axis = 0
                # print("Asse 0\n")
            else:
                axis = 1  # potrebbe essere y,
                # print("Asse 1\n")

        coordinate = np.array(
            [int(rect[0][0] + x1),
             int(rect[0][1] + y1),
             model_height,
             1],
            dtype=np.float32)

        coordinate[:2] /= image_color.shape[1], image_color.shape[0]
        coordinate[:2] -= 0.5
        coordinate[:2] *= (0.900, 0.900)  # table size
        coordinate = np.dot(camera_frame, coordinate)
        coordinate[2] = model_height
        # print("Capezzolo --> ", pose_id)
        # print("Sbagliata X --> ", coordinate[0])
        # print("Sbagliata Y --> ", coordinate[1])

        if (coordinate[0] > 0):
            x = coordinate[0] - (coordinate[0]*0.06896)
        else:
            x = coordinate[0] - (coordinate[0]*0.05872)

        if (coordinate[1] > -0.558000):
            y = coordinate[1] + ((-0.5580 - coordinate[1])*0.06)
        else:
            y = coordinate[1] + ((-0.5580 - coordinate[1])*0.06)

        coordinate[0] = x
        coordinate[1] = y


       ###################################################################################################################################################################
        appendi = 0
        appendj = 0
        if(coordinate[0] < 0):
            appendi = 0
        else:
            appendi = 1

        if(coordinate[1] > - 0.475):
            appendj = 0
        else:
            appendj = 1
        
        name_model = MODELS[clss_id] + "_" + str(appendi) + "_" + str(appendj)
        print("NAME = ", name_model)



        rospy.wait_for_service("/gazebo/get_model_state")
        brick_state_srv = rospy.ServiceProxy(
        '/gazebo/get_model_state', GetModelState)
        # Change this to your model name
        brick_state = brick_state_srv(name_model, "")
        print(brick_state)
        
        brick_pose = copy.deepcopy(brick_state.pose)
        nuovax = brick_pose.position.x
        nuovay = brick_pose.position.y

        print("Corretta X --> ", coordinate[0])
        print("Corretta Y --> ", coordinate[1])

        coordinate[0] = nuovax
        coordinate[1] = nuovay

        print("NuovaX ---> ", nuovax)
        print("NuovaY ---> ", nuovay)
        
        ###################################################################################################################################################################


        # print("Size0 ", model_size[0])
        # print("Size1 ", model_size[1])
        # print("Size2 ", model_size[2])

      
        # print("Model Z --> ", coordinate[2])
        # yaw = angle/90*(np.pi/2)
        # yaw += math.pi
        angle = rect[2] + 90 if rect[1][0] < rect[1][1] else rect[2]
        # print("YAW0: ", angle)
        angle %= 180
        # print("YAW1: ", angle)
        angle = 180 - angle - 90
        # print("YAW2: ", angle) 
        yaw = (angle/180 * math.pi)
        # print("YAW3: ", yaw)

        # print("POSE", pose_id)
        # print("x", coordinate[0])
        # print("y", coordinate[1])

        rotType = 2
        pitch = 0
        roll = 0
        g = size0[0]/2
        z = 0

        if clss_id == 0 or clss_id == 1 or clss_id == 2 or clss_id == 3 or clss_id == 4 or clss_id == 5 or clss_id == 6 or clss_id == 7 or clss_id == 8:
            gripper = -0.16
        else:
            gripper = 0.17

        # Calculate the object quaternion
        if pose_id == 0:    # OK ---- UP
            rotType = 0
            yaw = yaw #+ (math.pi/2)
            pitch = 0
            roll = 3.14
            z = size2[clss_id]/2 
            # if clss_id == 0 or clss_id == 1 or clss_id == 2 or clss_id == 3 or clss_id == 4 or clss_id == 5 or clss_id == 6 or clss_id == 7 or clss_id == 8:
            #     gripper = -0.16
            # else:
            #     gripper = 0.17

        elif pose_id == 1:  # DOWN
            rotType = 1
            angleOK = (abs(angleOK) * math.pi)/180 
            # yaw = angleOK
            roll = math.pi/2
            pitch = yaw + math.pi
            yaw = math.pi
            if(clss_id == 0):
                yaw = 0
            z = model_height - 0.04
            if(clss_id == 8):
                coordinate[1] -= abs(((size1[clss_id]/2) - g)*math.cos(pitch))
                if(pitch > 3.14):
                    coordinate[0] += abs(((size1[clss_id]/2) - g)*math.sin(pitch))
                else:
                    coordinate[0] -= abs(((size1[clss_id]/2) - g)*math.sin(pitch))
                print("8")
            if(clss_id == 5):
                coordinate[1] -= abs(((size1[clss_id]/2) - g)*math.cos(pitch))
                if(pitch > 3.14):
                    coordinate[0] += abs(((size1[clss_id]/2) - g)*math.sin(pitch))
                else:
                    coordinate[0] -= abs(((size1[clss_id]/2) - g)*math.sin(pitch))
                print("4")
            # if clss_id == 0 or clss_id == 1 or clss_id == 2 or clss_id == 3 or clss_id == 4 or clss_id == 5 or clss_id == 6 or clss_id == 7 or clss_id == 8:
            #     gripper = -0.16
            # else:
            #     gripper = 0.17


















        elif pose_id == 2:  # NORTH

            angleOK = (abs(angleOK) * math.pi)/180 
            yaw = angleOK
            print("YAWINT: ",yaw)
            gripper = size1[clss_id]
            pitch = 0
            roll = 3.14
            if(clss_id == 0 or clss_id == 2 or clss_id == 4):
                # z = size0[clss_id] - g
                if(clss_id == 2 or clss_id == 4):
                    gripper = 0.17
                z = model_height - g
            if(clss_id == 9):
                # z = size1[clss_id] - g
                z = model_height - g
                roll = math.pi/2
                pitch = yaw + math.pi
                yaw = 0
            if(clss_id == 10):
                    # z = size1[clss_id] - (g/3)
                    z = model_height/2
                    roll = math.pi/2
                    pitch = yaw + math.pi
                    yaw = 0
            if(clss_id == 5 or clss_id == 8):
                 z = model_height - g
                 yaw += (math.pi/2)
            if axis == 1:
                if(clss_id == 3):
                    z = model_height - g
                    gripper = -0.16
                    if(yaw > 0):
                        yaw += math.pi
                    else:
                        yaw += -math.pi
                if(clss_id == 0):
                    # z = size1[clss_id] - g
                    z = model_height - g
                    gripper = -0.16
                if(clss_id == 2):
                     # z = size1[clss_id] - g
                    z = model_height - g
                    roll = math.pi/2
                    pitch = yaw + math.pi
                    yaw = 0
                    gripper = -0.16
                if(clss_id == 5 or clss_id == 8 or clss_id == 6):
                    # z = size1[clss_id]/2
                    z = model_height/2 - g
                    roll = math.pi/2
                    pitch = yaw + math.pi
                    yaw = 0
                # if(clss_id == 9):
                #     z = size1[clss_id] - g
                #     roll = math.pi/2
                #     pitch = yaw
                #     yaw = 0
                # if(clss_id == 10):
                #     z = size1[clss_id] - (g/3)
















        elif pose_id == 3:  # SOUTH
            angleOK = (abs(angleOK) * math.pi)/180 
            # pitch = (angleOK)
            # roll = math.pi/2
            gripper = size1[clss_id]
            # yaw = yaw + (math.pi)
            yaw = angleOK - (math.pi)
            print("YAWINT: ",yaw)
            pitch = 0
            roll = 3.14
            if(clss_id == 0 or clss_id == 2 or clss_id == 4):
                # z = size0[clss_id] - g
                if(clss_id == 2 or clss_id == 4):
                    gripper = 0.17
                z = model_height - g
            if(clss_id == 9):
                # z = size1[clss_id] - g
                z = model_height - g
                roll = math.pi/2
                pitch = yaw + math.pi
                yaw = 0
            if(clss_id == 10):
                    # z = size1[clss_id] - (g/3)
                    z = model_height/2
                    roll = math.pi/2
                    pitch = yaw + math.pi
                    yaw = 0
            if(clss_id == 5 or clss_id == 8):
                 z = model_height - g
                 yaw += (math.pi/2)
            if axis == 1:
                if(clss_id == 3):
                    z = model_height - g
                    gripper = -0.16
                    if(yaw > 0):
                        yaw += math.pi
                    else:
                        yaw += -math.pi
                if(clss_id == 0):
                    # z = size1[clss_id] - g
                    z = model_height - g
                    gripper = -0.16
                if(clss_id == 2):
                     # z = size1[clss_id] - g
                    z = model_height - g
                    roll = math.pi/2
                    pitch = yaw + math.pi
                    yaw = 0
                    gripper = -0.16
                if(clss_id == 5 or clss_id == 8 or clss_id == 6):
                    # z = size1[clss_id]/2
                    z = model_height/2 - g
                    roll = math.pi/2
                    pitch = yaw + math.pi
                    yaw = 0
                # if(clss_id == 9):
                #     z = size1[clss_id] - g
                #     roll = math.pi/2
                #     pitch = yaw
                #     yaw = 0
                # if(clss_id == 10):
                #     z = size1[clss_id] - (g/3)






        elif pose_id == 4:  # EAST
            angleOK = (abs(angleOK) * math.pi)/180 
            # pitch = angleOK + math.pi/2
            # roll = math.pi/2
            gripper = size1[clss_id]
            #yaw = yaw + (math.pi)
            yaw = angleOK - (math.pi/2)
            print("YAWINT: ",yaw)
            pitch = 0
            roll = 3.14
            if(clss_id == 0 or clss_id == 2 or clss_id == 4):
                # z = size0[clss_id] - g
                if(clss_id == 2 or clss_id == 4):
                    gripper = 0.17
                z = model_height - g
            if(clss_id == 9):
                # z = size1[clss_id] - g
                z = model_height - g
                roll = math.pi/2
                pitch = yaw + math.pi
                yaw = 0
            if(clss_id == 10):
                    # z = size1[clss_id] - (g/3)
                    z = model_height/2
                    roll = math.pi/2
                    pitch = yaw + math.pi
                    yaw = 0
            if(clss_id == 5 or clss_id == 8):
                 z = model_height - g
                 yaw += (math.pi/2)
            if axis == 1:
                if(clss_id == 3):
                    z = model_height - g
                    gripper = -0.16
                    if(yaw > 0):
                        yaw += math.pi
                    else:
                        yaw += -math.pi
                if(clss_id == 0):
                    # z = size1[clss_id] - g
                    z = model_height - g
                    gripper = -0.16
                if(clss_id == 2):
                     # z = size1[clss_id] - g
                    z = model_height - g
                    roll = math.pi/2
                    pitch = yaw + math.pi
                    yaw = 0
                    gripper = -0.16
                if(clss_id == 5 or clss_id == 8 or clss_id == 6):
                    # z = size1[clss_id]/2
                    z = model_height/2 - g
                    roll = math.pi/2
                    pitch = yaw + math.pi
                    yaw = 0
                # if(clss_id == 9):
                #     z = size1[clss_id] - g
                #     roll = math.pi/2
                #     pitch = yaw
                #     yaw = 0
                # if(clss_id == 10):
                #     z = size1[clss_id] - (g/3)







        elif pose_id == 5:  # WEST
            angleOK = (abs(angleOK) * math.pi)/180 
            # pitch = angleOK - math.pi/2
            # roll = math.pi/2
            gripper = size1[clss_id]
            yaw = angleOK + (math.pi/2)
            print("YAWINT: ",yaw)
            pitch = 0
            roll = 3.14
            if(clss_id == 0 or clss_id == 2 or clss_id == 4):
                # z = size0[clss_id] - g
                if(clss_id == 2 or clss_id == 4):
                    gripper = 0.17
                z = model_height - g
            if(clss_id == 9):
                    # z = size1[clss_id] - g
                    z = model_height - g
                    roll = math.pi/2
                    pitch = yaw + math.pi
                    yaw = 0
            if(clss_id == 10):
                        # z = size1[clss_id] - (g/3)
                        z = model_height/2
                        roll = math.pi/2
                        pitch = yaw + math.pi
                        yaw = 0
            if(clss_id == 5 or clss_id == 8):
                 z = model_height - g
                 yaw += (math.pi/2)
            if axis == 1:
                if(clss_id == 3):
                    z = model_height - g
                    gripper = -0.16
                    if(yaw > 0):
                        yaw += math.pi
                    else:
                        yaw += -math.pi
                if(clss_id == 0):
                        # z = size1[clss_id] - g
                        z = model_height - g
                        gripper = -0.16
                if(clss_id == 2):
                     # z = size1[clss_id] - g
                    z = model_height - g
                    roll = math.pi/2
                    pitch = yaw + math.pi
                    yaw = 0
                    gripper = -0.16
                if(clss_id == 5 or clss_id == 8 or clss_id == 6):
                        # z = size1[clss_id]/2
                        z = model_height/2 - g
                        roll = math.pi/2
                        pitch = yaw + math.pi
                        yaw = 0
                    # if(clss_id == 9):
                    #     z = size1[clss_id] - g
                    #     roll = math.pi/2
                    #     pitch = yaw
                    #     yaw = 0
                    # if(clss_id == 10):
                    #     z = size1[clss_id] - (g/3)




        else:
            raise ValueError("Unknown pose id: {}".format(pose_id))

        
        if((clss_id == 0 or clss_id == 2 or clss_id == 4) and pose_id != 0 and pose_id != 1):
            if(yaw > 0):
                yaw += math.pi
            else:
                yaw += -math.pi


        # print("Angoli: ")
        # print("Yaw: ", yaw)
        # print("Pitch: ", pitch)
        # print("Roll: ", roll)
        # print("\n\n\n")


        # print("Gripper: ", gripper)
        # todo rivedere rotazione
        output.x = coordinate[0]
        output.y = coordinate[1]
        output.z = z
        output.r = roll + ((rotType)*10)
        output.p = pitch
        output.y_1 = yaw
        output.type = clss_id
        output.gWidth = gripper

        pub_model.publish(output)

############################################## DA QUI
        # previsioni_classi[attuale] = clss_id

        # previsioni_classi[attuale] = clss_id
        # previsioni_orientamento[attuale] = rotType
        # riordinati[attuale] = copy.deepcopy(output)
        # attuale = attuale + 1
############################################## A QUI
        time.sleep(0.5)
        """
            VISUALIZATION
        """

        # visualize the yolo bounding box
        cv2.rectangle(image_color, (x1, y1), (x2, y2), (255, 255, 255), 1)

        # # visualize silhouette
        box = np.int0(cv2.boxPoints(rect) + (x1, y1))
        cv2.drawContours(image_color, [box], 0, (255, 0, 0), 2)

        # # visualize the pose
        # text = f"{pose_id}"
        # cv2.putText(image_color, text, (x1+10, y1-5),
        #             cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        # visualize the class
        text = f"{MODELS[clss_id]} POSE{pose_id}"
        cv2.putText(image_color, text, (x1, y2+10),
                    cv2.FONT_HERSHEY_PLAIN, 1, (255, 255, 255), 1)

    image_view = image_color



    # print("Classi: ", previsioni_classi)
    # print("Ordinamento: ", previsioni_orientamento)
##################################################################################################################DA QUI
    # ordinati_orientamento = ['0','0','0','0','0','0','0','0','0','0','0','0']
    # corrente = 0

    # for x in range (12):
    #     if(previsioni_orientamento[x] != 1):
    #         ordinati_orientamento[corrente] = x
    #         corrente = corrente + 1
    #         print(corrente)

    # for x in range (12):
    #     if(previsioni_orientamento[x] == 1):
    #         ordinati_orientamento[corrente] = x
    #         corrente = corrente + 1
    #         print(corrente)


    # # print("Ordinamento: ", ordinati_orientamento)




    # #riordinati = ['0','0','0','0','0','0','0','0','0','0','0','0']
    # questa = 0

    # #Dritti, leterali, ribaltati
    # for x in range (12):
    #     if(riordinati[x].type == 6 and (riordinati[x].r < 10)):
    #         print("Classe, 0  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 6 and (riordinati[x].r > 20 and riordinati[x].r < 30)):
    #         print("Classe, 2  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 6 and (riordinati[x].r > 10  and riordinati[x].r < 20)):
    #         print("Classe, 1  ", riordinati[x])
    #         pub_model.publish(riordinati[x])




    # for x in range (12):
    #     if(riordinati[x].type == 3 and (riordinati[x].r < 10)):
    #         print("Classe, 0  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 3 and (riordinati[x].r > 20 and riordinati[x].r < 30)):
    #         print("Classe, 2  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 3 and (riordinati[x].r > 10  and riordinati[x].r < 20)):
    #         print("Classe, 1  ", riordinati[x])
    #         pub_model.publish(riordinati[x])


    # for x in range (12):
    #     if(riordinati[x].type == 4 and (riordinati[x].r < 10)):
    #         print("Classe, 0  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 4 and (riordinati[x].r > 20 and riordinati[x].r < 30)):
    #         print("Classe, 2  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 4 and (riordinati[x].r > 10  and riordinati[x].r < 20)):
    #         print("Classe, 1  ", riordinati[x])
    #         pub_model.publish(riordinati[x])




    # for x in range (12):
    #     if(riordinati[x].type == 1 and (riordinati[x].r < 10)):
    #         print("Classe, 0  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 1 and (riordinati[x].r > 20 and riordinati[x].r < 30)):
    #         print("Classe, 2  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 1 and (riordinati[x].r > 10  and riordinati[x].r < 20)):
    #         print("Classe, 1  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    
    # for x in range (12):
    #     if(riordinati[x].type == 2 and (riordinati[x].r < 10)):
    #         print("Classe, 0  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 2 and (riordinati[x].r > 20 and riordinati[x].r < 30)):
    #         print("Classe, 2  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 2 and (riordinati[x].r > 10  and riordinati[x].r < 20)):
    #         print("Classe, 1  ", riordinati[x])
    #         pub_model.publish(riordinati[x])




    # for x in range (12):
    #     if(riordinati[x].type == 0 and (riordinati[x].r < 10)):
    #         print("Classe, 0  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 0 and (riordinati[x].r > 20 and riordinati[x].r < 30)):
    #         print("Classe, 2  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 0 and (riordinati[x].r > 10  and riordinati[x].r < 20)):
    #         print("Classe, 1  ", riordinati[x])
    #         pub_model.publish(riordinati[x])


    
    # for x in range (12):
    #     if(riordinati[x].type == 9 and (riordinati[x].r < 10)):
    #         print("Classe, 0  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 9 and (riordinati[x].r > 20 and riordinati[x].r < 30)):
    #         print("Classe, 2  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 9 and (riordinati[x].r > 10  and riordinati[x].r < 20)):
    #         print("Classe, 1  ", riordinati[x])
    #         pub_model.publish(riordinati[x])




    # for x in range (12):
    #     if(riordinati[x].type == 7 and (riordinati[x].r < 10)):
    #         print("Classe, 0  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 7 and (riordinati[x].r > 20 and riordinati[x].r < 30)):
    #         print("Classe, 2  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 7 and (riordinati[x].r > 10  and riordinati[x].r < 20)):
    #         print("Classe, 1  ", riordinati[x])
    #         pub_model.publish(riordinati[x])


    # for x in range (12):
    #     if(riordinati[x].type == 8 and (riordinati[x].r < 10)):
    #         print("Classe, 0  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 8 and (riordinati[x].r > 20 and riordinati[x].r < 30)):
    #         print("Classe, 2  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 8 and (riordinati[x].r > 10  and riordinati[x].r < 20)):
    #         print("Classe, 1  ", riordinati[x])
    #         pub_model.publish(riordinati[x])




    # for x in range (12):
    #     if(riordinati[x].type == 5 and (riordinati[x].r < 10)):
    #         print("Classe, 0  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 5 and (riordinati[x].r > 20 and riordinati[x].r < 30)):
    #         print("Classe, 2  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 5 and (riordinati[x].r > 10  and riordinati[x].r < 20)):
    #         print("Classe, 1  ", riordinati[x])
    #         pub_model.publish(riordinati[x])



    # for x in range (12):
    #     if(riordinati[x].type == 10 and (riordinati[x].r < 10)):
    #         print("Classe, 0  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 10 and (riordinati[x].r > 20 and riordinati[x].r < 30)):
    #         print("Classe, 2  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

    # for x in range (12):
    #     if(riordinati[x].type == 10 and (riordinati[x].r > 10  and riordinati[x].r < 20)):
    #         print("Classe, 1  ", riordinati[x])
    #         pub_model.publish(riordinati[x])

############################################################################################################################################################A QUI

    # print(riordinati)
    sys.exit("Ended")


if __name__ == "__main__":

    # Ignore warnings due to YOLOv5 spamming the console when running on CPU
    warnings.simplefilter("ignore")


    # Setting default device for pytorch
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_grad_enabled(False)

    print(f"ultimate_vision 🤖\n\n\n")
    rospy.init_node("ultimate_vision")

    #camera_frame, camera_view, camera_matrix, dist_coeffs = init("kinect")

  #################### CAMERA INFO #########################################################################################
    camera_info = rospy.wait_for_message(
        "/camera/color/camera_info", CameraInfo)
    rospy.wait_for_service("/gazebo/get_model_state")
    camera_state_srv = rospy.ServiceProxy(
        '/gazebo/get_model_state', GetModelState)
    # Change this to your model name
    camera_state = camera_state_srv("kinect", "")

############################## CAMERA POSE ##########################################################################################################

    camera_pose = copy.deepcopy(camera_state.pose)
    orientation = Quaternion(
        x=camera_pose.orientation.x,
        y=camera_pose.orientation.y,
        z=camera_pose.orientation.z,
        w=camera_pose.orientation.w)
    # orientation uses robotic axes convention, convert to standard camera axes
    orientation = np.dot(orientation.rotation_matrix,
                         np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]]))
    camera_pose.orientation = Quaternion(matrix=orientation)

############################## END CAMERA POSE ###########################################################################################################


    # Build camera reference frame
    camera_frame = np.zeros((4, 4), dtype=np.float64)
    camera_frame[:, 3] = [camera_pose.position.x,
                          camera_pose.position.y, camera_pose.position.z, 1]
    camera_frame[:3, :3] = camera_pose.orientation.rotation_matrix

    # Convert camera pose to numpy
    camera_pose.position = np.array((
        abs(camera_pose.position.x),
        abs(camera_pose.position.y),
        camera_pose.position.z), dtype=np.float64)
    # Convert quaternion to pyquaternion
    camera_pose.orientation = PyQuaternion(
        x=camera_pose.orientation.x,
        y=camera_pose.orientation.y,
        z=camera_pose.orientation.z,
        w=camera_pose.orientation.w
    )
    camera_view = (camera_info.width, camera_info.height)
    camera_matrix = np.array(camera_info.K).reshape((3, 3))
    dist_coeffs = np.array(camera_info.D)

  # ------------------------------------------------------

    yolo = torch.hub.load(
        f"{PKG_PATH}/yolo/yolov5",
        "custom",
        path=f"{PKG_PATH}/yolo/best.20epoch.pt",
        force_reload=True,
        device=device,
        source="local").eval()

    custom_cnn = Orientation().eval()
    custom_cnn.load_state_dict(torch.load(
        f"{PKG_PATH}/orientation/last.pt", map_location=device))

    pub_model = rospy.Publisher('brick', message, queue_size=10000)

    sub_image = message_filters.Subscriber("/camera/color/image_raw", Image)
    sub_depth = message_filters.Subscriber("/camera/depth/image_raw", Image)
    ts = message_filters.TimeSynchronizer(
        [sub_image, sub_depth], 1, reset=True)  # exact sync
    ts.registerCallback(camera_callback)

    rate = rospy.Rate(1)
    image_view = np.zeros((camera_view[1], camera_view[0], 3), dtype=np.uint8)
    # Visualize results from camera_callback
    while not rospy.is_shutdown():
        cv2.imshow("Visual", image_view)
        cv2.waitKey(1)
        rate.sleep()
