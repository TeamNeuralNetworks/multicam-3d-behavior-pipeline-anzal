import cv2
import cv2.aruco as aruco
import numpy as np

img = cv2.imread("Calibration/board/face_frame0.jpg")
if img is None:
    print("Could not read face_frame0.jpg")
    exit(1)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

dictionary = aruco.getPredefinedDictionary(aruco.DICT_6X6_50)
board7x5 = aruco.CharucoBoard([7, 5], 15.0, 10.0, dictionary)
charuco_detector7x5 = aruco.CharucoDetector(board7x5)
corners1, ids1, _, _ = charuco_detector7x5.detectBoard(gray)
print("FaceCam 7x5 Detected corners:", len(corners1) if corners1 is not None else 0)

