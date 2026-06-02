import toml
from anipose.common import get_calibration_board

config = toml.load("Calibration/config.toml")
config['manual_verification'] = {'manually_verify': False}

board = get_calibration_board(config)

rows = board.detect_video("Calibration/board/MirrorSideCam_board.mp4", skip=200, progress=False)
print("Total rows:", len(rows))
print("Detected valid frames:", sum(1 for r in rows if r['ids'] is not None and len(r['ids']) > 0))
