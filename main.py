import numpy as np
from processing.processing import play_video

if __name__ == "__main__":
    video_path = "videos/test2.mp4"
    
    K = np.array([[350, 0, 320],        # Focal length from estimate_intrinsics.py
                  [0, 350, 180],        # Principal point: center of the 640x360 frame
                  [0, 0, 1]], dtype=np.float32)
    
    # Use the play_video function from display.py 
    play_video(video_path, K)

