import cv2
import toml
from anipose.common import get_calibration_board

config = toml.load("Calibration/config.toml")
board = get_calibration_board(config)

cap = cv2.VideoCapture("Calibration/calibration/MirrorSideCam_board.mp4")
ret, frame = cap.read()
if ret:
    corners, ids = board.detect_image(frame)
    print("MirrorSideCam Frame 0 detected corners:", len(corners) if corners is not None else 0)

cap = cv2.VideoCapture("Calibration/calibration/FaceCam_board.mp4")
ret, frame = cap.read()
if ret:
    corners, ids = board.detect_image(frame)
    print("FaceCam Frame 0 detected corners:", len(corners) if corners is not None else 0)
