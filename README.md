# Monocular Visual SLAM

![Resulting map](images/result.png)

*The map built from `videos/test2.mp4`: 3D points in blue, the car's path in red. Units are camera steps, not meters.*

SLAM is a technique used in robotics and computer vision to enable a device to build a map of an unknown environment while simultaneously determining its location within that map.

Monocular SLAM (which is built in this project), relies solely on a single camera, making it lightweight but challenging due to scale ambiguity and reliance on visual cues.

## Problem Statement
**Problem**: We have a video from a car’s dashcam → we want to draw a map of the surrounding environment (or at least the car’s moving trajectory). → we also want to localize the car within that map.

**Approach**: 

- The video can be split into individual frames.
- How do we get a map from these frames? → Look at how things move between frames.
- How do we track movement? → Find keypoints (important spots) in each frame. → Match those keypoints across frames to see what moved where.
- What do we do with matches? → Use the matched keypoints to estimate how the camera (car) moved. → Compute the camera’s rotation and position change (motion) using the matches.
- How do we estimate motion → Calculate a matrix (like the essential matrix) that shows the camera’s shift. → Break it down into rotation and direction the car traveled.
- What next for the map? → Use the motion and matched keypoints to find 3D locations of those points. → Triangulate by combining the camera’s positions to pinpoint where keypoints are in space.
- Then what? → Build a 3D map from these points (a sparse cloud of landmarks). → Update the car’s position and the map with each new frame.

## Proposed Pipeline

```text
Pipeline: Twitch SLAM (Monocular SLAM Toy Implementation)

|__1. Input Acquisition and Preprocessing
|  |
|  |_1.1. Video Input 
|  |
|  |_1.2. Preprocessing 
|     |
|     |__1.2.1. Downscaling
|     |
|     |__1.2.2. Camera Calibration
|
|__2. Feature Detection and Matching
|  | 
|  |_2.1. Keypoint Detection
|  |
|  |_2.2. Feature Matching
|     |
|     |_2.2.1. Matching
|     |
|     |_2.2.2. Filtering
|
|__3. Camera Motion Estimation
|  |
|  |_3.1. Essential Matrix Computation
|  |
|  |_3.2. Pose Decomposition
|
|__4. Triangulation for 3D mapping
|  |
|  |_4.1. Projection Matrix formation
|  |
|  |_4.2. 3D Point Computation
|
|__5. Integration and Tracking
|  |
|  |_5.1. Pose Accumulation
|  |
|  |_5.2. Map Update
|
|__6. Visualization and Output
   |
   |_6.1. 2D Visualization
   |
   |_6.2. 3D Visualization
```
---
## How to Run

**Requirements**: Python 3 with OpenCV, NumPy and Matplotlib (tested with Python 3.12, OpenCV 4.6, NumPy 1.26 and Matplotlib 3.6), on a computer with a display.

```bash
pip install opencv-python numpy matplotlib
python3 main.py
```

Run it from the root folder of the project:
- A window shows the matches between consecutive frames. Press `q` to stop early.
- When the video ends (or after `q`), a 3D plot of the map and the car's path opens.

**To use another video**:
1. Put the video in `videos/` and change the path in `main.py` and at the bottom of `camera_properties/estimate_intrinsics.py`.
2. Run `python3 camera_properties/estimate_intrinsics.py` and copy the printed matrix to `K` in `main.py`.
3. Set `horizon_row` at the top of `processing/processing.py`: the row (in the 1/4 size frame) where the road meets the horizon.

**Main settings** (top of `processing/processing.py`):

| Setting | Value | Meaning |
|---|---|---|
| `max_depth` | 50 | Farthest 3D point to keep (1 = one camera step) |
| `min_forward` | 0.7 | Smallest forward part of a camera step to accept |
| `horizon_row` | 238 | Image row where the road meets the horizon |

## Project Structure

```text
main.py                                 # Starts the pipeline: video path and camera matrix K
extractor/extractor.py                  # Feature detection, tracking and matching
processing/processing.py                # Motion estimation, triangulation, map and visualization
camera_properties/estimate_intrinsics.py  # Estimates K from the video
images/                                 # Images used in this README
logs/                                   # Development notes
videos/                                 # Test video
```

---
## Main Content

### 1. Input Acquisition and Preprocessing

- **Why It’s needed?** SLAM starts with raw sensory data  — here, a sequence of images from a monocular camera.  These images provide the visual information needed to detect landmarks and estimate motion. Preprocessing ensures the data is in a usable format (e.g., manageable resolution, grayscale for feature detection)
- **Method**:
    - Used OpenCV’s `cv2.VideoCapture` to read frames from a pre-recorded video file.
    - The script `main.py` passes the video path and the camera matrix `K` to `play_video` in `processing/processing.py`, which will process each frame, detect keypoints, match them, estimate the camera motion, and then display the results.
    - Tried ORB, SIFT, and cv2.goodFeaturesToTrack for feature extraction.
    - Frames are downscaled to 1/4 of their size (2562x1440 → 640x360) and only every 3rd frame is used. → Less computation, and the car moves far enough between two frames to measure the motion.

- **Experiments and Evaluations**:
    - **ORB (Oriented FAST and Rotated BRIEF)**:
        ![ORB Feature Detection](images/ORB.png)
        - **Observation**: The detected keypoints are spread out but seem to focus on strong edges, particularly around cars and lane markings.
        - **Strengths**:
            - Fast and efficient for real-time application.
            - Detects rotation-invariant keypoints.
            - Works well on high-contrast regions.
        - **Weaknesses**:
            - Not the best at detecting finer details.
            - Not scale-invariant (keypoints might change at different distances)

    - **SIFT (Scale-Invariant Feature Transform)**
        ![SIFT Feature Detection](images/SIFT.png)
        - **Observation**: Keypoints appear to be **more distributed across the image**, especially in textured areas like trees and road signs.
        - **Strengths**:
            - Excellent at detecting **fine-grained details**.
            - Scale and rotation-invariant.
            - Best for **matching features across multiple frames**.
        - **Weaknesses**:
            - Computationally expensive as the observed output video is so slow. (not ideal for real-time application).

    - **goodFeaturesToTrack**:
        ![Good Features to Track](images/goodFeaturesToTrack.png)
        - **Observation**: The detected corners are **concentrated in high-contrast areas**, but a lot of weak or unnecessary points are detected when too many are allowed.
        - **Strengths**:
            - Fast and efficient for motion tracking.
            - Works well with optical flow algorithms. 
            - Tunable parameters for reducing false positives.
        - **Weaknesses**:
            - Not scale-invariant.
            - Can sometimes miss corners if parameters are not well-tuned.

    - **AKAZE (Accelerated-KAZE)**:
        ![AKAZE](images/AKAZE.png)
        - **Observation**: The detected keypoints are somewhat similar to SIFT but with **faster computation time**.
        - **Strengths**:
            - Better keypoints detection.
            - Scale and rotation-invariant.
        - **Weaknesses**:
            - Slower than ORB.
            - Not as precise as SIFT.

---

### 2. Feature Detection and matching

This step extracts keypoints and descriptors from video frames and matches them across consecutive frames to track movement, a critical foundation for estimating camera motion in the SLAM pipeline.

**<ins>Detection</ins>**:

- **Implementation Methods**: Several feature detection algorithms are tested in `extractor/extractor.py`:
    - **AKAZE**: Chosen for its balance of speed and robustness. Uses `cv2.AKAZE_create()` to detect keypoints and compute binary descriptors.
    - **ORB**: Fast and lightweight, using `cv2.ORB_create()`—suitable for real-time but less robust to scale/rotation changes.
    - **SIFT**: Slower but highly robust (`cv2.SIFT_create()`), excels in varied lighting and perspectives.
    - **GoodFeaturesToTrack**: Detects strong corners (`cv2.goodFeaturesToTrack`)—simple and fast, but has no descriptors, so its corners are followed with optical flow instead of being matched by descriptors.
    
- **Current Choice:** **goodFeaturesToTrack + optical flow** (`track_corners`). AKAZE and ORB were the earlier choice; the experiments below explain how the project got there and why it changed.

- **AKAZE Details**:
    - Generates **binary descriptors** — strings of bits (0s and 1s).
    - Example: A descriptor might look like `101010...` (256 or 486 bits, depending on settings).
    - **Why binary?** Fast to compare (using Hamming distance) and memory-efficient.

- **Problem 1**: AKAZE failed to detect features in less textured regions like roads, paint strips, etc., making it hard to deliver high quality characteristics and uniform quantity and distribution over frames.

<figure>
    <img src="images/low quality.png" alt="Low Quality Features">
    <figcaption>AKAZE fails to capture the features in low-texture regions, also the number of detected features is limited in higher region.</figcaption>
</figure>

<p>

- **Solution**: Combine AKAZE with another detector such as ORB that also produces binary descriptors to supplement.
    - **AKAZE**: For high-quality features in textured regions.
    - **ORB**: For additional features in less textured areas.

- **Problem 2**: The ORB and AKAZE combination successfully detects much more keypoints, but still fails to capture keypoints in regions like road, lane-markings, curbs, etc.

- **Solution**: 
    - Enhance Road Features with Preprocessing (e.g., `cv2.Canny` for edge detection) to highlight road lines and boundaries.
    - Supplement with Road-specific detectors (e.g., `cv2.goodFeaturesToTrack`) to capture corners and edges in low-texture areas.
-> By combining these detectors, the function aims to improve the number and quality of matches between consecutive frames in a dashcam video.

**<ins>Matching:</ins>**

- **Goal**: Match keypoints between frames to find correspondences (e.g., “This corner in frame 1 is here in frame 2”), enabling motion estimation.
- **Approach 1**: Using OpenCV’s **Brute-Force Matcher** (`cv2.BFMatcher`) with `NORM_HAMMING` for AKAZE’s binary descriptors:
    - **What is `BFMatcher`?**
        - A brute-force matcher: Exhaustively checks all possible pairs of descriptors between two frames to find the most similar ones based on a distance metric.
        - **Distance Metric**: Hamming Distance, specifically designed for binary data.
    - **Hamming Distance**:
        - Measures the number of positions where two binary strings differ.
        - Example:
            - Descriptor 1: `1010`.
            - Descriptor 2: `1001`.
            - Hamming Distance = 2 (differs at positions 3 and 4).
        - Why using it? Because it’s efficient for binary descriptors (like AKAZE’s), counting bit mismatches directly.
    - **1-NN Matching (`match()`):**
        - Finds the nearest neighbor (smallest Hamming distance) for each descriptor in frame 1 from frame 2.
        - Parameter `crossCheck = True` ensures mutual best matches — e.g., point A matches B, and B matches A back — reducing false positives.
        - Simple and fast, but can give incorrect results because of noise, lighting changes, similar objects, etc.
    - **K-NN Matching (`knnMatch`)**:
        - Returns the top k nearest neighbors per descriptor.
        - Applies **Lowe’s ratio test**: `ratio = best_distance / second_best_distance < 0.65` keeps only distinctive matches (e.g., best is much closer than second-best).
        - Filters out ambiguous matches in noisy data (e.g., repetitive road lines or occluded objects).

- **Approach 2**: Since Brute-Force Matching can be slow due to exhaustive search, we can leverage methods like FLANN (Fast Library for Approximate Nearest Neighbors) to approximate nearest neighbor.
    - **FLANN**: A library for fast nearest neighbor search in high-dimensional spaces.
    - **Mechanism**: It builds an index of descriptors (e.g., using LSH for binary descriptors) and searches for matches efficiently. For binary descriptors, it uses Hamming distance and parameters like `table_number=6` and `key_size=12` to optimize speed and accuracy.
    - **Implementation**: 
        - `cv2.FlannBasedMatcher` is used with parameters for AKAZE descriptors.
        - Matches are filtered using Lowe’s ratio test.

- **Approach 3 (current)**: Skip descriptors and **track** the corners from one frame to the next with **Lucas-Kanade optical flow** (`cv2.calcOpticalFlowPyrLK`):
    - **Mechanism**: Take the small image patch around a corner in frame 1 → look near the same place in frame 2 → find the shift that makes both patches look the same. An image pyramid (small → large copies of the frame) lets it follow big movements.
    - **Forward-backward check**: Track each corner from frame 1 to frame 2, then back to frame 1. If it doesn't come back within 0.5 pixels of where it started, the match is dropped.
    - **Why it replaced descriptor matching?** Consecutive dashcam frames look almost the same, so tracking works well and gives more matches with sub-pixel positions. On the test video, descriptor matching left a few steps without a valid motion and the path bent to the left; with optical flow every step is valid and the path is nearly straight.
- **Reducing Outliers in Matches**:
    - **RANSAC (Random Sample Consensus)**: A robust method to estimate parameters of a mathematical model from a set of observed data containing outliers.
        - **Mechanism**: It iteratively samples a minimal subset of matches (e.g., 8 matches to compute the fundamental matrix), builds a model, and counts how many other matches (inliers) fit this model within a threshold (e.g., reprojection error < 3.0 pixels). The model with the most inliers is selected, and outliers are discarded. 

    - **MAGSAC**: A newer variant of RANSAC, used in the current version (`cv2.USAC_MAGSAC`).
        - **Mechanism**: Instead of one hard limit between inliers and outliers, it scores each model over a range of limits. → Less sensitive to the chosen threshold.
    - **Lowe's ratio test**: 
        - **Purpose**: Descriptor matching can produce ambiguous matches, especially in repetitive regions like trees or sky. Lowe’s ratio test filters out unreliable matches by ensuring the best match is significantly better than the second-best.
        - **Mechanism**: For each keypoint, the matcher finds the two nearest descriptors in the other frame (using Hamming distance for binary descriptors like AKAZE/ORB). A match is kept if the distance to the closest descriptor is less than 0.65 times the distance to the second closest, indicating high confidence.
        - **Example**: A keypoint’s closest match has a Hamming distance of 30, and the second closest is 50. Since 30 < 0.65 * 50 (32.5), the match is kept; otherwise, it’s discarded as ambiguous.

<figure>
    <img src="images/Final_Matching_result.png" alt="Final Matching Result">
    <figcaption>The matching result of the earlier version, after combining AKAZE, ORB, and goodFeaturesToTrack. The quality and quantity of features and matches are way better than using AKAZE alone.</figcaption>
</figure>

<p>

**<ins>Pipeline Overview</ins>**:

The `track_corners` function in `extractor.py` (current version) follows these steps:

1. **Preprocessing**: Convert both frames to grayscale.

2. **Corner Detection**: Find up to 1500 corners in the first frame with `goodFeaturesToTrack`, at least 7 pixels apart so they spread over the image.

3. **Tracking**: Follow the corners to the second frame with `calcOpticalFlowPyrLK`, then back to the first frame.

4. **Filtering**: Keep only the corners that come back within 0.5 pixels.

5. **Return**: Output keypoints and matches for motion estimation. The remaining outliers are removed by MAGSAC when computing the essential matrix (next section).

**Earlier version**: `extract_akaze_orb_features` (kept in `extractor.py` for reference, no longer used):

1. Enhance road features with `preprocess_image` (CLAHE → Gaussian blur → Canny edges → blend with original image).
2. Detect AKAZE (threshold 0.008) and ORB (up to 1500) features, plus road corners from `goodFeaturesToTrack` with ORB descriptors.
3. Match the three groups separately with Brute-Force 1-NN and `crossCheck` (FLANN with Lowe's ratio test was tried before that).
4. Use RANSAC with the fundamental matrix to filter outlier matches.

---
### 3. Camera Motion Estimation

**🚗 <ins>My Approach</ins>**:

Imagine your camera on a car taking pictures while driving on a highway. We want to figure out how the camera moves between two pictures -- did it go forward or turn? This is called **camera motion estimation**.

To do this, we use the matching points from the previous step, and a special camera "cheat sheet" called the **intrinsic matrix (K)** to solve this puzzle and find the camera's **rotation** (how it turned) and **translation** (how it moved).

- Inputs:
    - `matches`: The good matches between two frames.
    - `Intrinsic matrix`: The camera's internal settings, like focal length and optical center.

- Outputs:
    - `R`: The rotation matrix, showing how the camera turned.
    - `t`: The translation vector, showing how the camera moved.

```text
Matches (pixel coordinates)
--------------------------------------------------
pts1:                pts2:                # pts1, pts2: lists containing corresponding keypoints
[ (x_1, y_1)_1 ]     [ (x_2, y_2)_1 ]     # in two consecutive frames (pixel coordinates)
[ (x_1, y_1)_2 ]     [ (x_2, y_2)_2 ]     # e.g., (x_1, y_1)_1 corresponds to (x_2, y_2)_1
[     ...      ]     [     ...      ]     # Extracted from good_matches using kp1[m.queryIdx].pt and kp2[m.trainIdx].pt
[ (x_1, y_1)_n ]     [ (x_2, y_2)_n ]
--------------------------------------------------
          |
          |
          | Use K to convert x = [x, y, 1]^T to x̂ = K^(-1) * x
          | # x = [x, y, 1]^T: Homogeneous pixel coordinates of a point
          | # x̂: Normalized camera coordinates (after applying K^(-1))
          |
          |
          v
Matches (normalized camera coordinates)
--------------------------------------------------
x̂_1:                 x̂_2:                 # x̂_1, x̂_2: Corresponding points in normalized coordinates
[ x̂_1_1 ]            [ x̂_2_1 ]            # x̂_1_i = K^(-1) * [x_1_i, y_1_i, 1]^T
[ x̂_1_2 ]            [ x̂_2_2 ]            # x̂_2_i = K^(-1) * [x_2_i, y_2_i, 1]^T
[  ...  ]            [  ...  ]
[ x̂_1_n ]            [ x̂_2_n ]
--------------------------------------------------
          |
          |
          |
          | Compute based on x̂_2^T * E * x̂_1 = 0
          | # Uses the 5-point algorithm with MAGSAC (a variant of RANSAC)
          |
          |
          v
Essential Matrix E
--------------------------------------------------
# E: 3x3 matrix encoding relative rotation and translation
# Satisfies the epipolar constraint: x̂_2^T * E * x̂_1 = 0
--------------------------------------------------
```

**🧮 <ins>Two Important Kinds of Matrices</ins>**:
- **Fundamental Matrix (F)**:
    - Use this when you **don't know the camera's internal details** (like lens size, sensor size, etc.).
    - It tells you how points in one image relate to lines in the other.
    Think of it as saying: "If this dot is here in the first image, then in the second image, it must be **somewhere along this line**."
    But it doesn't tell you **how far** something is in real life.

- **Essential Matrix (E)**:
    - Use this when you **know the camera's internal details** (called **intrinsics**).
    - It gives you much more powerful info: you can actually get the **rotation** and **translation** of the camera (i.e., how it moved and turned).
    - This lets you start building a 3D model from your 2D images.

So it's like:
- Fundamental Matrix = "Hey, you moved, but I don't know how big your camera lens is."
- Essential Matrix = "Ah, I know how your camera works! Now I can really figure out how you moved."

![image](images/Essential_Matrix.png)

**📷 <ins>What does a Calibrated Camera mean</ins>**:

Imagine wearing glasses 📐. If you know the exact specs of your glasses (like lens strength, thickness), then you can correct your view and say exactly how far away things are.
A **calibrated camera** is like a camera that has been measured very carefully—you know exactly:
- The size of the sensor
- The zoom level (focal length)
- Where the center of the image is

This info lets you turn **pixel positions** into **real-world info**.

So, in summary:
- **Calibrated Camera**: We know K (the camera’s settings, like its lens zoom and center point).
    - **Pros**: We can find the movement (rotation and direction of translation; the distance stays unknown with one camera).
    - **Cons**: We need K, which requires extra work to get.
- **Un-Calibrated Camera**: We don’t know K.
    - **Pros**: Easier to start since we don’t need K.
    - **Cons**: We can’t get the exact movement, just a rough idea.

**⚖️  <ins>Estimating the Camera's Intrinsic Matrix</ins>**:

To estimate the camera's `intrinsic matrix` (`K`) for our visual SLAM project, there are two approaches:
1. chessboard calibration,
2. scene geometry. 

Since we’re using a dash-cam video from the internet, we can’t access the physical camera for chessboard calibration. Instead, we use the scene geometry approach, which is less accurate than chessboard calibration but sufficient for our needs.

The scene geometry approach exploits:

1. `Straight lane lines` and `road edges` in highway footage, providing perspective cues.
2. `Vanishing points`, where parallel lines (e.g., lane markings) converge, helping infer the focal length and principal point.

The relationship between vanishing points and the intrinsic matrix can be expressed as: $v_i^{\top} w v_j = 0$ (for orthogonal vanishing points)

where $v_i, v_j$ are the vanishing points, and $w = (KK^T)^{-1}$ is the image of the absolute conic.

With $fx = fy = f$ and the principal point $c$ at the image center, this becomes $f^2 = -(v_1 - c) \cdot (v_2 - c)$. So two vanishing points of perpendicular directions are enough to get the focal length, and then K.

To construct `K`, we need:

1. `Focal length` (fx, fy): Determines the camera’s field of view.
2. `Principal point` (cx, cy): The optical center of the image.

The focal length calculation requires:

1. Two vanishing points per frame, one for each direction (the road and the vertical edges of buildings, poles, etc.).
2. The frame’s principal point.

So the final pipeline to compute the intrinsic matrix (`camera_properties/estimate_intrinsics.py`) is as follows:

1. Sample 30 evenly spaced frames from the video and resize them to 1/4, the same size used by the main pipeline (K depends on the image size).
2. Convert each frame to grayscale.
3. Reduce noise using Gaussian blur.
4. Detect edges using Canny edge detection.
5. Detect lines using Hough Transform (`cv2.HoughLinesP`).
6. Split lines into two groups per frame (near-vertical and near-horizontal) using a slope threshold of 45 degrees.
7. Find the vanishing point of each group with RANSAC: try many pairs of lines and keep the intersection that most lines agree with. Frames without a clear vanishing point are skipped.
8. Assume the principal point is at the frame’s center (width/2, height/2).
9. Calculate the focal length (fx = fy) of each frame with the formula above, then take the **median** over all frames, so a few bad frames don't change the result.
10. Construct K as [[fx, 0, cx], [0, fy, cy], [0, 0, 1]].

For the test video this gives a focal length of about 350 pixels.

**🧠 <ins>How We Derive the Essential Matrix</ins>**:
- **What we have**:
    1. **Matches**:
        - `kp1`, `kp2`: Lists of keypoints from two consecutive frames (e.g., up to 1500 corners per frame).
        - `good_matches`: A list of matches that passed the forward-backward check, where each match is a `cv2.DMatch` object linking a keypoint in `kp1` to a keypoint in `kp2`. Each match provides a pair of corresponding 2D points in pixel coordinates (e.g., (x1, y1) in frame 1 and (x2, y2) in frame 2).
    2. **Intrinsic Matrix (K)**:
        - A $3 \times 3$ matrix ![matrix](images/k.png), where $fx, fy$ are the focal lengths in pixels, and $(cx, cy)$ is the principal point (image center). This matrix relates pixel coordinates to normalized camera coordinates.
- **Goal: Compute the Essential Matrix (E)**:

The essential matrix E is a 3x3 matrix that encodes the relative pose (rotation R and translation t) between two camera views, assuming the cameras are calibrated (i.e., we know K). It relates corresponding points in normalized camera coordinates and satisfies the epipolar constraint: $\mathbf{x}_2^TE\mathbf{x}_1 = 0$
where $\mathbf{x}_1$ and $\mathbf{x}_2$ are the `normalized coordinates` of corresponding points in the two frames.
- **Approach to Compute the Essential Matrix**:
To compute E, we need to:
    1. **Extract Corresponding Points**:
        - From `good_matches`, extract the 2D pixel coordinates of matched points: $(x_1, y_1)$ from `kp1[m.queryIdx].pt` and $(x_2, y_2)$ from `kp2[m.trainIdx].pt` for each match `m`.
        - This gives us two arrays: pts1 (points in frame 1) and pts2 (points in frame 2), both in pixel coordinates.
    2. **Convert Pixel Coordinates to Normalized Camera Coordinates**:
        - The essential matrix operates on normalized camera coordinates, not pixel coordinates.
        - Use K to convert pixel coordinates $\mathbf{x} = [x, y, 1]^T$ to normalized coordinates $\mathbf{\hat{x}} = K^{-1}\mathbf{x}$.
        - Specifically, for a point $(x, y)$:  
       ![matrix](images/x.png) 

    3. **Compute the Essential Matrix**:
        - Use the normalized coordinates to compute E. The standard method is the `5-point algorithm`, which requires at least 5 pairs of corresponding points to estimate E (though more points improve robustness).
        - Since we have noise in the matches (e.g., outliers), we combine the 5-point algorithm with `MAGSAC` (`cv2.USAC_MAGSAC`) to filter out incorrect matches and estimate a robust E.
        - The 5-point algorithm minimizes the epipolar constraint while ensuring E has the correct structure (rank 2 with two equal non-zero singular values).
    4. **Decompose E into Rotation and Translation**:
        - Once we have E, we can decompose it into the relative rotation R (a 3x3 rotation matrix) and translation t (a 3x1 unit vector) between the two frames.
        - The decomposition yields four possible solutions for (R, t), but we can disambiguate them by checking which solution places the 3D points in front of both cameras (positive depth).
- **Pixel coordinates vs Camera coordinates**:
    1. **Pixel Coordinates**:
    **Definition**: Pixel coordinates refer to the 2D locations of points in an image as measured in the image plane, typically `in the units of pixels`. They are the raw coordinates output by image processing algorithms.
    `Pixel coordinates are affected by the camera's intrinsic parameters` (focal length and principal point).
    
    ![pixelcoordinates](images/pixel_coordinates.png)
    
    **Key Characteristics**: 
    - **Representation**: A point in pixel coordinates is denoted as $(x, y)$, where:
        - $x$: Horizontal position in pixels (from left to right).
        - $y$: Vertical position in pixels (from top to bottom).
        - Often extended to homogeneous coordinates for matrix operations: $\mathbf{x} = [x, y, 1]^T$
    - **Origin**: The origin $(0, 0)$ is typically at the **top-left corner** of the image.
    - **Units**: Pixels, which depend on the image resolution.
    - **Example**: A Keypoint at $(x_1, y_1) = (250.5, 300.2)$ in the first frame means it's 250.5 pixels right and 300.2 pixels down from the top-left corner of the image.

    2. **Camera Coordinates (Normalized Camera Coordinates)**:
    **Definition**: Camera coordinates represent 2D points in the camera's normalized image plane. These coordinates are obtained by removing the effects of the camera's intrinsic parameters (via $K^{-1}$) from the pixel coordinates, effectively placing points in a coordinate system where the camera's focal length is 1 and the principal point is at $(0, 0)$.

    **Key Characteristics**:
    - **Representation**: A point in normalized camera coordinates is denoted as $\hat{\mathbf{x}} = [u, v, 1]^T$, where:
        - $u$: Horizontal position in normalized units.
        - $v$: Vertical position in normalized units.
        - The third component is 1 in homogeneous coordinates.
    - **Origin**: The origin $(0, 0)$ is at the **center of the image**, not the top-left corner.
    - **Units**: Unitless, as they are normalized by the camera's intrinsic parameters.
    - **Relation to Pixel Coordinates**: Normalized camera coordinates are computed from pixel coordinates using the inverse of the intrinsic matrix K: $\mathbf{\hat{x}} = K^{-1}\mathbf{x}$
    
    ![conversion](images/Conversion.png)

    
    - **Purpose**: Normalized coordinates are used in algorithms like essential matrix computation because they represent points as they would appear in an idealized pinhole camera (no lens distortion or intrinsic scaling).

---

### 4. Triangulation for 3D Mapping

- **Why It’s needed?** The matches tell us where a point is in two images, but not how far away it is. Now that we know how the camera moved, we can draw a ray from each camera through the point → the place where both rays meet is its 3D location.
- **Method** (`triangulate_points`):
    1. **Projection matrices**: Put the first camera at the origin and the second one at the estimated pose: $P_1 = [I | 0]$ and $P_2 = [R | t]$.
    2. **Equations**: Each match gives 4 linear equations, written as $AX = 0$, where $X$ is the 3D point in homogeneous coordinates.
    3. **Solve**: Take the SVD of $A$. The last row of $V^{\top}$ is the best $X$; divide by its last value to get the 3D point.
    4. **Filter**: Keep only the points in front of both cameras and closer than `max_depth`. For far points the two rays are almost parallel, so a tiny pixel error becomes a huge depth error.

---

### 5. Integration and Tracking

**<ins>Pose Accumulation</ins>**:

- **Goal**: Section 3 only gives the motion between two frames. Chain all these small motions to get the full path of the car.
- **Method** (`compose_global_pose`): $R$ and $t$ move points from the previous camera to the current one, so we invert them to move the camera itself:
    - $R_{new} = R_{prev} R^{\top}$
    - $t_{new} = t_{prev} - R_{new} t$
- **Level start**: The dashcam is slightly tilted, which makes a flat road look like a slope in the 3D plot. `compute_level_rotation` computes the tilt from `horizon_row` and uses it as the first rotation, so the road stays level.
- **Rejecting bad steps**: A step is accepted only if there are enough matches and the camera moves mostly forward (`min_forward`). Otherwise the last pose is repeated.

**<ins>Map Update</ins>**:

- The 3D points of each step are moved from camera coordinates to world coordinates with $X_{world} = R_{prev} X + t_{prev}$, then added to the map.

---

### 6. Visualization and Output

- **2D**: The `SLAM Output` window shows two consecutive frames side by side with their matches.
- **3D** (`visualize_map`): A Matplotlib plot with the map points in blue and the car's path in red. The axes are Right, Forward and Up, all with the same scale.

---
## Results

On `videos/test2.mp4` (a straight, flat city street, 1100 frames → 366 processed frames):
- Every step gives a valid motion, no pose is repeated.
- The path is level and nearly straight, with a very slight bend.
- The map points form the building fronts on both sides of the street.

## Limitations

- **Unknown scale**: One camera can't tell the real distance traveled. Every step has length 1, so the map is not in meters, and changes in the car's speed are not visible.
- **Drift**: Small errors in each step add up over time. There is no loop closure or bundle adjustment to correct them, so strictly speaking this is visual odometry with a sparse map rather than a full SLAM system.
- **Estimated camera matrix**: K comes from vanishing points, not from a real calibration, and lens distortion is ignored.
- **Forward driving only**: `min_forward` rejects reversing and sideways motion.
- **Tested on one video**: Only a straight street so far, no sharp turns yet.
