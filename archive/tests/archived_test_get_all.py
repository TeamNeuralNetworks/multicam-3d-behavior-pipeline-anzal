import cv2
import cv2.aruco as aruco
import numpy as np
from aniposelib.boards import CharucoBoard

dictionary = aruco.getPredefinedDictionary(aruco.DICT_6X6_50)
board7x5 = CharucoBoard(7, 5, 15.0, 10.0, aruco_dict=dictionary)
charuco_detector7x5 = aruco.CharucoDetector(board7x5.board)
board7x5.charuco_detector = charuco_detector7x5

img = cv2.imread("Calibration/board/FrontCam_frame0.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

corners, ids = board7x5.detect_image(gray)
print("Corners:", type(corners), corners.shape if hasattr(corners, 'shape') else None)
print("Ids:", type(ids), ids.shape if hasattr(ids, 'shape') else None)

row = {'framenum': 0, 'corners': corners, 'ids': ids}
rows = board7x5.fill_points_rows([row])

objp, imgp = board7x5.get_all_calibration_points(rows)
print("objp length:", len(objp))
if len(objp) > 0:
    print("first objp shape:", objp[0].shape)

