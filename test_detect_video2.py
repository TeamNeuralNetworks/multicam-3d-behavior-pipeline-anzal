import toml
from anipose.common import get_calibration_board
import cv2

config = toml.load("Calibration/config.toml")
if 'manual_verification' not in config:
    config['manual_verification'] = {'manually_verify': False}

board = get_calibration_board(config)

rows = board.detect_video("Calibration/board/MirrorSideCam_board.mp4", skip=20, progress=False)
print("Total rows:", len(rows))
valid_count = sum(1 for r in rows if r['ids'] is not None and len(r['ids']) >= 8)
print("Detected valid frames (>=8 ids):", valid_count)

objp, imgp = board.get_all_calibration_points(rows)
print("objp valid points sets:", len(objp))
