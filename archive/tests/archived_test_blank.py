import cv2
import cv2.aruco as aruco
import numpy as np

img = np.zeros((100, 100, 3), dtype=np.uint8)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

dictionary = aruco.getPredefinedDictionary(aruco.DICT_6X6_50)
board7x5 = aruco.CharucoBoard([7, 5], 15.0, 10.0, dictionary)
charuco_detector7x5 = aruco.CharucoDetector(board7x5)
corners, ids, _, _ = charuco_detector7x5.detectBoard(gray)
print("type corners:", type(corners))
if corners is not None:
    print("len corners:", len(corners))
else:
    print("corners is None")
print("type ids:", type(ids))
