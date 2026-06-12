import os
from pathlib import Path
vpath = Path("/mnt/c/Users/edouard.ferrand/Documents/Data/Training/Model_M3M4/run_20260612_105407/11-14-48/SideCam.mp4")
unique_name = Path("/mnt/c/Users/edouard.ferrand/Documents/Data/Training/Model_M3M4/projects/test_link_SideCam.mp4")
try:
    if unique_name.exists(): unique_name.unlink()
    os.link(vpath, unique_name)
    print("Hardlink successful!")
    print("Realpath:", os.path.realpath(unique_name))
except Exception as e:
    print("Hardlink failed:", e)
