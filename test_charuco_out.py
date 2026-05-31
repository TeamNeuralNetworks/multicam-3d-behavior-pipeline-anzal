import cv2
import cv2.aruco as aruco

img = cv2.imread("Calibration/board/FrontCam_frame0.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

dictionary = aruco.getPredefinedDictionary(aruco.DICT_6X6_50)
board7x5 = aruco.CharucoBoard([7, 5], 15.0, 10.0, dictionary)
charuco_detector7x5 = aruco.CharucoDetector(board7x5)

corners, ids, markerCorners, markerIds = charuco_detector7x5.detectBoard(gray)
print("corners type:", type(corners))
if corners is not None:
    print("corners shape:", corners.shape)
    print("corners example:", corners[0] if len(corners)>0 else None)

print("ids type:", type(ids))
if ids is not None:
    print("ids shape:", ids.shape)
    print("ids example:", ids[0] if len(ids)>0 else None)
