from ultralytics import YOLO
import tensorflow as tf
import keras
import os
from roboflow import Roboflow

import _Motobike
import _LP_Helmet
import _ReadLP
import _myFunc
import config
import json
import cv2
from ultralytics import YOLO
import numpy as np
import pandas as pd
#---------------------------------- INIT MODEL ----------------------------------

char_width = 35
char_height = 50    

def Init_Model():
    Detect_Moto_model = YOLO(config.MOTO_MODEL_PATH)
    ReadChar_model = keras.models.load_model(config.LP_CHAR_MODEL_PATH)
    #Load API Roboflow
    with open(config.ROBOFLOW_CONFIG_PATH) as f:
        rf_config = json.load(f)
        ROBOFLOW_API_KEY = rf_config["ROBOFLOW_API_KEY"]
        ROBOFLOW_WORKSPACE_ID = rf_config["ROBOFLOW_WORKSPACE_ID"]
        print(ROBOFLOW_WORKSPACE_ID)
        ROBOFLOW_PROJECT_ID = rf_config["ROBOFLOW_PROJECT_ID"]
        ROBOFLOW_VERSION_NUMBER = rf_config["ROBOFLOW_VERSION_NUMBER"]
    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    workspace = rf.workspace(ROBOFLOW_WORKSPACE_ID)
    project = workspace.project(ROBOFLOW_PROJECT_ID)
    version = project.version(ROBOFLOW_VERSION_NUMBER)
    Detect_LP_model = version.model
    return Detect_Moto_model, Detect_LP_model, ReadChar_model

def Program(Detect_Moto_model, Detect_LP_model, ReadChar_model, path, start_frame = 0, stop_frame = 0):
    config.ensure_dirs()
    stop_flag = False
    cap = cv2.VideoCapture(path)
    seconds_interval = 0.7
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames_to_extract = int(fps * seconds_interval) # 30 * 1 = 30 frame_to_extract
    current_frame = 0 
    frame_count = 0  
    traffic_dir_path = config.TRAFFIC_DIR
    moto_dir_path = config.MOTO_DIR
    _myFunc.delete_files(traffic_dir_path)
    _myFunc.delete_files(moto_dir_path)
    while cap.isOpened() and not stop_flag:
        success, frame = cap.read()
        if success:
            if frame_count == 0:
                if stop_frame != 0:
                    if current_frame < stop_frame: 
                        current_frame += 1
                        frame_count = (frame_count + 1) % frames_to_extract
                        continue
                index_img = current_frame // frames_to_extract
                image_traffic_path = os.path.join(traffic_dir_path, f"image{current_frame // frames_to_extract:04d}.jpg")
                cv2.imwrite(image_traffic_path, frame)
                motobike_img = _Motobike.image_detect(Detect_Moto_model, frame, moto_dir=moto_dir_path, screen_threshold=0.1, index_img=index_img)
                for filename in os.listdir(moto_dir_path):
                    if filename.startswith(f"image{index_img}_"):
                        motobike_path = os.path.join(moto_dir_path, filename)
                        print(motobike_path)
                        if motobike_path:
                            chartest, plate_img, helmet_img, nohelmet_img = _LP_Helmet.image_detect(Detect_LP_model, motobike_path)
                            if np.array(chartest).any() and np.array(plate_img).any() and (np.array(helmet_img).any() or np.array(nohelmet_img)):
                                if(len(chartest) > 0):
                                    lp_infor = _ReadLP.ReadLP(ReadChar_model, chartest)
                                    name, gmail = _myFunc.get_client_info(lp_infor, config.USER_DATA_PATH)
                                    print(name, gmail, lp_infor)
                                else:
                                    print("Error to Read LP") 
                            else:
                                continue
                        else:
                            continue
            current_frame += 1
            frame_count = (frame_count + 1) % frames_to_extract
        else:
            break
    cap.release()
    return current_frame

# # -------------------------------------------------------- TEST --------------------------------------------------------
