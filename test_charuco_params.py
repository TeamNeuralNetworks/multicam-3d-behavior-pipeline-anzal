import cv2
import cv2.aruco as aruco

img = cv2.imread("Calibration/board/FrontCam_frame0.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

dictionary = aruco.getPredefinedDictionary(aruco.DICT_6X6_50)
board7x5 = aruco.CharucoBoard([7, 5], 15.0, 10.0, dictionary)

detector_params = aruco.DetectorParameters()
detector_params.cornerRefinementMethod = aruco.CORNER_REFINE_CONTOUR
detector_params.adaptiveThreshWinSizeMin = 50
detector_params.adaptiveThreshWinSizeMax = 700
detector_params.adaptiveThreshWinSizeStep = 50
detector_params.adaptiveThreshConstant = 0

charuco_detector = aruco.CharucoDetector(board7x5)
charuco_detector.setDetectorParameters(detector_params)

corners, ids, _, _ = charuco_detector.detectBoard(gray)
if corners is not None:
    print("corners shape:", corners.shape)
else:
    print("corners is None")
