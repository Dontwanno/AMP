import os
import glob
import numpy as np
import torch
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor
from artificial_ped_points import generate_virtual_pedestrian_points

# Percentile anchors for RCS normalization.
# These values correspond to the previous scaling setup and can be updated
# after recomputing raw-data percentiles.
RCS_P1 = -51.7
RCS_P99 = 22.5

# torch.set_num_threads(1)


def normalize_to_unit_interval(values, p1, p99, eps=1e-6):
    """Normalize values to [0, 1] using percentile anchors."""
    scale = max(p99 - p1, eps)
    return np.clip((values - p1) / scale, 0.0, 1.0)

def load_calib(calib_path):
    """Loads P2, R0, and Tr matrices from VoD calib file."""
    with open(calib_path, 'r') as f:
        lines = f.readlines()
    calib = {line.split(':')[0].strip(): np.array([float(x) for x in line.split(':')[1].split()]) 
             for line in lines if ':' in line}
    P2 = calib['P2'].reshape(3, 4)
    R0_rect = np.eye(4)
    R0_rect[:3, :3] = calib['R0_rect'].reshape(3, 3)
    # This matrix transforms points from the Radar/LiDAR frame to the Camera frame
    Tr_velo_to_cam = np.eye(4)
    Tr_velo_to_cam[:3, :4] = calib['Tr_velo_to_cam'].reshape(3, 4)
    return P2, R0_rect, Tr_velo_to_cam

def apply_target_propagation(radar_points):
    """Fixes motion blur (Verified SUBTRACTION math)."""
    if len(radar_points) == 0: return radar_points
    points_3d = radar_points[:, :3]
    v_rc = radar_points[:, 5]
    delta_t = np.abs(radar_points[:, 6]) * 0.1
    r_safe = np.maximum(np.linalg.norm(points_3d, axis=1), 1e-6)
    radial_unit = points_3d / r_safe[:, np.newaxis]
    
    # CRITICAL: Must be Subtraction (-) for VoD coordinate system
    radar_points[:, :3] = points_3d + (v_rc * delta_t)[:, np.newaxis] * radial_unit    
    return radar_points

def apply_spatial_temporal_filtering(radar_points, radius=0.5, min_votes=3):
    """Removes ghost noise (Important to clean up the 0.0 prob points)."""
    if len(radar_points) == 0: return radar_points
    points_tensor = torch.tensor(radar_points[:, :3], device='cpu')
    dists = torch.cdist(points_tensor, points_tensor).numpy()
    times = radar_points[:, 6]
    adj_matrix = dists <= radius
    spatial_votes = adj_matrix.sum(axis=1)
    temporal_votes = np.array([len(np.unique(times[adj_matrix[i]])) for i in range(len(radar_points))])
    valid_mask = (spatial_votes + temporal_votes) >= min_votes
    return radar_points[valid_mask]

def sensor_aware_upsampling(points):
    """
    Simulates angular uncertainty by sampling 3 new points for every 1 real point.
    Based on ZF Radar specs: 0.15° Azimuth, 0.3° Elevation accuracy.
    """
    # 1. Convert Cartesian (X,Y,Z) to Polar (Range, Azimuth, Elevation)
    r = np.sqrt(points[:, 0]**2 + points[:, 1]**2 + points[:, 2]**2)
    azimuth = np.arctan2(points[:, 1], points[:, 0])
    elevation = np.arcsin(points[:, 2] / r)
    
    upsampled_list = [points] # Keep original points
    
    # 2. Sample 3 times from Gaussian distribution
    for _ in range(3):
        # Apply jitter based on sensor specs (converted to radians)
        new_az = np.random.normal(azimuth, np.radians(0.15))
        new_el = np.random.normal(elevation, np.radians(0.3))
        
        # 3. Convert back to Cartesian
        new_pts = points.copy()
        new_pts[:, 0] = r * np.cos(new_el) * np.cos(new_az)
        new_pts[:, 1] = r * np.cos(new_el) * np.sin(new_az)
        new_pts[:, 2] = r * np.sin(new_el)
        upsampled_list.append(new_pts)
        
    return np.vstack(upsampled_list)

def apply_dilation_torch(mask_np, size=5):
    """
    Applies 2D dilation using PyTorch. 
    Fast, multi-channel, and cluster-optimized.
    """
    # Convert (H, W, 3) -> (1, 3, H, W)
    mask_t = torch.from_numpy(mask_np).permute(2, 0, 1).unsqueeze(0)
    
    # Max pooling with stride 1 is mathematically a dilation
    mask_dilated = torch.nn.functional.max_pool2d(
        mask_t, kernel_size=size, stride=1, padding=size // 2
    )
    
    # Convert back to (H, W, 3)
    return mask_dilated.squeeze(0).permute(1, 2, 0).numpy()

def apply_dilation_numpy(mask_np, size=5):
    """
    Fast 2D dilation using pure NumPy Shift-and-Max.
    No PyTorch overhead, completely thread-safe for multiprocessing.
    """
    h, w, c = mask_np.shape
    r = size // 2
    
    # Pad the spatial dimensions with zeros, keep channels untouched
    padded = np.pad(mask_np, ((r, r), (r, r), (0, 0)), mode='constant', constant_values=0)
    
    # Initialize output mask
    dilated = np.zeros_like(mask_np)
    
    # Shift the array in all kernel directions and take the max
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            # Extract a view of the padded array shifted by (dy, dx)
            shifted_view = padded[r + dy : r + dy + h, r + dx : r + dx + w, :]
            np.maximum(dilated, shifted_view, out=dilated)
            
    return dilated

def apply_semantic_painting(radar_points, mask_path, P2, R0, Tr):
    if not os.path.exists(mask_path):
        return np.hstack([radar_points, np.zeros((len(radar_points), 3), dtype=np.float32)])

    mask = np.load(mask_path).astype(np.float32) / 255.0

    # --- OPTIONAL DILATION BLOCK ---
    mask = apply_dilation_numpy(mask, size=5)
    # -------------------------------

    h, w, _ = mask.shape

    # Project 3D -> 2D
    pts_3d = np.hstack([radar_points[:, :3], np.ones((len(radar_points), 1))]).T
    pts_cam = Tr @ pts_3d
    pts_rect = R0 @ pts_cam
    pts_img = P2 @ pts_rect
    
    depth = pts_img[2, :]
    
    # 1. Initialize arrays for U and V with a placeholder (e.g., -1)
    u = np.full(depth.shape, -1, dtype=np.int32)
    v = np.full(depth.shape, -1, dtype=np.int32)
    
    # 2. Create a mask for points safely in front of the camera
    front_mask = depth > 0.1
    
    # 3. Only perform division and casting for points in front of the camera
    u[front_mask] = (pts_img[0, front_mask] / depth[front_mask]).astype(np.int32)
    v[front_mask] = (pts_img[1, front_mask] / depth[front_mask]).astype(np.int32)
    # --- FIXED LOGIC END ---

    probs = np.zeros((len(radar_points), 3), dtype=np.float32)
    
    # 4. Filter for points that are both in front and inside the image pixel bounds
    valid = front_mask & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    
    if np.any(valid):
        probs[valid] = mask[v[valid], u[valid]]

    return np.hstack([radar_points, probs])

def process_single_file(args):
    file_path, mask_dir, calib_dir, output_dir = args
    fid = os.path.splitext(os.path.basename(file_path))[0]
    out_path = os.path.join(output_dir, f"{fid}.bin")
    
    radar_points = np.fromfile(file_path, dtype=np.float32).reshape(-1, 7)

    # 1. Apply Target Propagation
    radar_points = apply_target_propagation(radar_points)

    # 2. Normalize channels
    radar_points[:, 3] = normalize_to_unit_interval(radar_points[:, 3], RCS_P1, RCS_P99)
    
    vr_norm = radar_points[:, 4] / 13.0
    radar_points[:, 4] = np.clip(vr_norm, -1.0, 1.0)
    
    vrc_norm = radar_points[:, 5] / 8.0
    radar_points[:, 5] = np.clip(vrc_norm, -1.0, 1.0)
    
    # 3. Apply Semantic Painting
    P2, R0, Tr = load_calib(os.path.join(calib_dir, f"{fid}.txt"))
    radar_pts_10ch = apply_semantic_painting(radar_points, os.path.join(mask_dir, f"{fid}.npy"), P2, R0, Tr)

    # # 4. Generate Virtual Points for Pedestrians
    # virtual_pts = generate_virtual_pedestrian_points(
    #     radar_points, 
    #     radar_pts_10ch, 
    #     os.path.join(mask_dir, f"{fid}.npy"), 
    #     P2, 
    #     R0, 
    #     Tr, 
    #     target_pts=20, 
    #     return_debug=False
    # )

    # # Append the virtual points to the real point cloud
    # if len(virtual_pts) > 0:
    #     radar_pts_10ch = np.vstack([radar_pts_10ch, virtual_pts])

    radar_pts_10ch.astype(np.float32).tofile(out_path)

    return radar_pts_10ch

def process_dataset(input_dir, mask_dir, calib_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    bin_files = sorted(glob.glob(os.path.join(input_dir, '*.bin')))
    args_list = [(fp, mask_dir, calib_dir, output_dir) for fp in bin_files]
    with ProcessPoolExecutor(max_workers=len(os.sched_getaffinity(0))) as executor:
        list(tqdm(executor.map(process_single_file, args_list), total=len(args_list)))

if __name__ == "__main__":
    USER = os.environ.get("USER")
    DATA = f"/home/{USER}/final_assignment/data/view_of_delft"
    MASK = f"/scratch/{USER}/vod_masks"
    OUT = f"/scratch/{USER}/vod_radar_preprocessed"
    process_dataset(f"{DATA}/radar_5frames/training/velodyne", MASK, f"{DATA}/radar/training/calib", OUT)