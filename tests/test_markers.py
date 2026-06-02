import cv2
import cv2.aruco as aruco

img = cv2.imread("Calibration/board/frame0.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

dictionary = aruco.getPredefinedDictionary(aruco.DICT_4X4_50)
parameters = aruco.DetectorParameters()
detector = aruco.ArucoDetector(dictionary, parameters)

corners, ids, rejectedImgPoints = detector.detectMarkers(gray)
print("Detected markers 4x4:", len(ids) if ids is not None else 0)

dictionary2 = aruco.getPredefinedDictionary(aruco.DICT_5X5_50)
detector2 = aruco.ArucoDetector(dictionary2, parameters)
corners2, ids2, _ = detector2.detectMarkers(gray)
print("Detected markers 5x5:", len(ids2) if ids2 is not None else 0)

dictionary3 = aruco.getPredefinedDictionary(aruco.DICT_6X6_50)
detector3 = aruco.ArucoDetector(dictionary3, parameters)
corners3, ids3, _ = detector3.detectMarkers(gray)
print("Detected markers 6x6:", len(ids3) if ids3 is not None else 0)

dictionary4 = aruco.getPredefinedDictionary(aruco.DICT_7X7_50)
detector4 = aruco.ArucoDetector(dictionary4, parameters)
corners4, ids4, _ = detector4.detectMarkers(gray)
print("Detected markers 7x7:", len(ids4) if ids4 is not None else 0)

