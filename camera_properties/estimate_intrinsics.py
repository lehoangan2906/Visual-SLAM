#!/usr/bin/python3

import cv2
import random
import numpy as np

INLIER_ANGLE = np.radians(1.0)
RANSAC_TRIALS = 1000


def line_intersection(line1, line2):
    """
    Function to find the intersection point of two lines.
    Used to find the vanishing points.
    """
    x1, y1, x2, y2 = line1[0]
    x3, y3, x4, y4 = line2[0]
    
    # Calculate the intersection point using the determinant method
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)

    # Check if the lines are parallel
    if abs(denom) < 1e-6:
        return None

    # Calculate the intersection point
    px = ((x1*y2 - y1*x2)*(x3 - x4) - (x1 - x2)*(x3*y4 - y3*x4)) / denom
    py = ((x1*y2 - y1*x2)*(y3 - y4) - (y1 - y2)*(x3*y4 - y3*x4)) / denom

    return (px, py)



def get_slope(line):
    """
    Function to calculate the slope of a line.
    """
    x1, y1, x2, y2 = line[0]
    if x2 - x1 == 0:
        return float('inf')

    return (y2 - y1) / (x2 - x1)


def lines_pointing_at(point, segments):
    """
    Function to mark the segments that point at the given point within INLIER_ANGLE
    """
    # Compute the direciton of each segment
    starts, ends = segments[:, :2], segments[:, 2:]
    directions = ends - starts

    # Compute the direction from each segment's midpoint to the point
    to_point = point - (starts +ends) / 2

    # Compare the angle between the two directions using the cross product
    cross = directions[: , 0] * to_point[:, 1] - directions[:, 1] * to_point[:, 0]          # |a| * |b| * sin(angle)
    lengths = np.linalg.norm(directions, axis = 1) * np.linalg.norm(to_point, axis = 1)     # |a| * |b|

    return np.abs(cross) < np.sin(INLIER_ANGLE) * lengths


def fit_common_point(segments):
    """
    Function to find the point closest to all the segments' lines (least squares).
    Longer segments count more
    """
    # Compute the normal of each segment (i.e., ít direction rotated by 90 degrees)
    directions = segments[:, 2:] - segments[:, :2]
    normals = np.column_stack((-directions[:, 1], directions[:, 0]))     # Shape: (N, 2)

    # A point p is on the line if normal    p = normal . start
    offsets = np.sum(normals * segments[:, :2], axis=1)                 # Shape: (N,)

    return np.linalg.lstsq(normals, offsets, rcond=None)[0]


def find_vanishing_point(lines_group, is_plausible):
    """
    Function to find the point that most lines in the group point at (RANSAC)
    """
    # Convert the lines into an array of segments
    segments = np.array(lines_group, dtype=float).reshape(-1, 4)        # Shape: (N, 4)
    lengths = np.linalg.norm(segments[:, 2:] - segments[:, :2], axis=1) # In pixels

    # Keep the candidate with the most votes (i.e., thje largest total length of inliers)
    best_inliers = np.zeros(len(segments), dtype=bool)
    for _ in range(RANSAC_TRIALS):
        # Intersect two randcxom lines to get a candidate point
        candidate = line_intersection(*random.sample(lines_group, 2))
        if candidate is None or not is_plausible(candidate):
            continue

        # longer lines count more, since their direction is more accurate
        inliers = lines_pointing_at(np.array(candidate), segments)
        if lengths[inliers].sum() > lengths[best_inliers].sum():
            best_inliers = inliers

    # Two lines always meet somewhere, so a third one has to agree
    if best_inliers.sum() < 3:
        return None

    # Refine the point using all the inliers
    return fit_common_point(segments[best_inliers])


def estimate_intrinsic_matrix(video_path, num_frames=30, verbose=True):
    """
    Estimate the camera's intrinsic matrixs (K) using the vanishing point method.

    Args:
        video_path (str): Path to the source video file.
        num_frames (int): Number of frames to sample for averaging.
        verbose (bool): If True, print additional information like errors.

    Returns;
        np.ndarrays: 3x3 intrinsic matrix K
    """


    # =============== Read the video file and extract frames ===============
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Could not open video file: {video_path}")
        return None


    # Get the total number of frames
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < num_frames:
        print(f"Video has fewer than {num_frames} frames")
        return None

    
    # Sample evenly spaced indices from the video
    frame_indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    frames = []
    height, width = None, None

    
    # Read the sampled frames from the video
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue

        # Downscale frame to match display.py (1/4 of the original size)
        frame = cv2.resize(frame, (frame.shape[1]//4, frame.shape[0]//4))
        frames.append(frame)    # Append the frame to the list

        # Get the height and width of the first frame
        if height is None:
            height, width = frame.shape[:2]

    cap.release()    # Release the video capture object
    if not frames:
        if verbose:
            print("No frames were read from the video.")
        return None


    # =============== Detect the vanishing points ===============
    vanishing_points_pairs = [] # Contains pairs of vanishing points in all sampled frames

    for frame in frames:
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Detect edges using Canny
        edges = cv2.Canny(blurred, threshold1=50, threshold2=150)

        # Detect lines using Hough Transform
        lines = cv2.HoughLinesP(edges, rho=1, theta=np.pi/180, threshold=50, minLineLength=50,maxLineGap=10)        # Numpy array containing multiple lines detected in the frame

        # Skip this frame if less than 2 lines are detected
        if lines is None or len(lines) < 2:
            continue

        # =============== Cluster lines into two groups based on slope (e.g., road direction and perpendicular)
        slopes = [get_slope(line) for line in lines]
        slopes = np.array(slopes)                   # Convert into numpy array
        finite_slopes = slopes[np.isfinite(slopes)]  # Filter out infinite slopes

        # Skip this frame if less than 2 finite slopes are detected
        if len(finite_slopes) < 2:
            continue


        # Cluster into two groups (e.g., road direction and perpendicular)
        # Use a simple threshold to separate near-vertical and near-horizontal lines
        slope_threshold = np.tan(np.pi/4)   # 45 degrees
        group1 = [lines[i] for i in range(len(lines)) if abs(slopes[i]) > slope_threshold]  # Near-vertical
        group2 = [lines[i] for i in range(len(lines)) if abs(slopes[i]) <= slope_threshold] # Near-horizontal



        # Check to ensure that we can compute at least 2 vanishing points for each frame
        if len(group1) < 2 or len(group2) < 2:
            continue


        # =============== Find the intersection points (vanishing points) from lines ===============

        # The vertical point is far above or below the frame, the road point is inside it
        vertical_vp = find_vanishing_point(group1, lambda p: not 0 <= p[1] < height)
        road_vp = find_vanishing_point(group2, lambda p: 0 <= p[0] < width and 0 <= p[1] < height)

        # skip if no vanishing points are found
        if vertical_vp is None or road_vp is None:
            continue

        vanishing_points_pairs.append((vertical_vp, road_vp))
        
    if not vanishing_points_pairs:
        if verbose:
            print("Could not detect two vanishing points in any frame.")
        return None


    # ============== Estimate the intrinsic matrix ==============

    # Assume that the principal point is at the center of the image
    cx = width / 2
    cy = height / 2
    center = np.array([cx, cy])

    # Calculate then focal length for each frame, since the camera tilts between frames
    # The two directions are perpendicular, so f^2 = -(vp1 - center) . (vp2 - center)
    f_squared = np.array([-np.dot(vertical_vp - center, road_vp - center)
                          for vertical_vp, road_vp in vanishing_points_pairs])

    f_squared = f_squared[f_squared > 0]    # filter out invalid frames

    if len(f_squared) == 0:
        if verbose:
            print("Invalid focal length calculation.")
        return None

    # Use the median to ignore the outlier frames
    f = np.median(np.sqrt(f_squared))

    fx = f
    fy = f

    # Construct the intrinsic matrix K
    K = np.array([[fx, 0, cx],
                 [0, fy, cy],
                 [0, 0, 1]], dtype=np.float32)

    return K

if __name__ == "__main__":
    video_path = "videos/test2.mp4"
    K = estimate_intrinsic_matrix(video_path)

    print(f"Estimated Intrinsic Matrix (K): {K}")
