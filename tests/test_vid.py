import cv2
cap = cv2.VideoCapture("Calibration/board/MirrorSideCam_board.mp4")
print("Opened:", cap.isOpened())
length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
print("Length:", length)
ret, frame = cap.read()
print("Ret:", ret)
if frame is not None:
    print("Frame shape:", frame.shape)
else:
    print("Frame is None")
