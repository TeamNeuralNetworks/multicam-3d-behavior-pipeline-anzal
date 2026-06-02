import cv2
import cv2.aruco as aruco
import numpy as np

img = cv2.imread("Calibration/board/frame0.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

dictionary = aruco.getPredefinedDictionary(aruco.DICT_6X6_50)
parameters = aruco.DetectorParameters()

board7x5 = aruco.CharucoBoard([7, 5], 15.0, 10.0, dictionary)
charuco_detector7x5 = aruco.CharucoDetector(board7x5)
corners1, ids1, _, _ = charuco_detector7x5.detectBoard(gray)
print("7x5 Detected corners:", len(corners1) if corners1 is not None else 0)

board5x7 = aruco.CharucoBoard([5, 7], 15.0, 10.0, dictionary)
charuco_detector5x7 = aruco.CharucoDetector(board5x7)
corners2, ids2, _, _ = charuco_detector5x7.detectBoard(gray)
print("5x7 Detected corners:", len(corners2) if corners2 is not None else 0)

