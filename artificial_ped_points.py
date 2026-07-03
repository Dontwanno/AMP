import networkx as nx
import numpy as np
import os
import torch
from collections import deque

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

def _connected_components_8(mask_bool):
    """Label 8-connected components in a boolean mask using BFS."""
    h, w = mask_bool.shape
    labels = -np.ones((h, w), dtype=np.int32)
    components = []
    next_label = 0

    for y in range(h):
        for x in range(w):
            if not mask_bool[y, x] or labels[y, x] != -1:
                continue

            q = deque([(y, x)])
            labels[y, x] = next_label
            comp_pixels = []

            while q:
                cy, cx = q.popleft()
                comp_pixels.append((cy, cx))

                for ny in range(max(0, cy - 1), min(h, cy + 2)):
                    for nx_ in range(max(0, cx - 1), min(w, cx + 2)):
                        if labels[ny, nx_] != -1:
                            continue
                        if not mask_bool[ny, nx_]:
                            continue
                        labels[ny, nx_] = next_label
                        q.append((ny, nx_))

            components.append(np.array(comp_pixels, dtype=np.int32))
            next_label += 1

    return labels, components


def generate_virtual_pedestrian_points(
    radar_points,
    painted_points,
    mask_path,
    P2,
    R0,
    Tr,
    target_pts=30,
    return_debug=False,
):
    """
    Generates artificial points for sparse pedestrians using NetworkX for 3D clustering 
    and PyTorch for fast 2D pixel assignment.
    """
    empty_points = np.empty((0, painted_points.shape[1]), dtype=np.float32)
    debug = {
        "num_instances": 0,
        "real_ped_points": 0,
        "virtual_ped_points": 0,
        "per_instance_real_counts": [],
        "per_instance_virtual_counts": [],
    }

    if not os.path.exists(mask_path):
        return (empty_points, debug) if return_debug else empty_points

    mask = np.load(mask_path).astype(np.float32) / 255.0
    mask = apply_dilation_numpy(mask, size=5)
    
    # Assumes channel 1 is Pedestrian.
    ped_mask = mask[:, :, 1] > 0.3 

    # Project existing points to 2D
    pts_3d = np.hstack([radar_points[:, :3], np.ones((len(radar_points), 1))]).T
    pts_cam = Tr @ pts_3d
    pts_rect = R0 @ pts_cam
    pts_img = P2 @ pts_rect

    depth = pts_img[2, :]
    front_mask = depth > 0.1

    u = np.full(depth.shape, -1, dtype=np.int32)
    v = np.full(depth.shape, -1, dtype=np.int32)

    u[front_mask] = (pts_img[0, front_mask] / depth[front_mask]).astype(np.int32)
    v[front_mask] = (pts_img[1, front_mask] / depth[front_mask]).astype(np.int32)

    h, w = mask.shape[:2]
    valid = front_mask & (u >= 0) & (u < w) & (v >= 0) & (v < h)

    # Find radar points that land inside the pedestrian mask
    in_ped_mask = np.zeros(len(radar_points), dtype=bool)
    if np.any(valid):
        in_ped_mask[valid] = ped_mask[v[valid], u[valid]]

    if not np.any(in_ped_mask):
        return (empty_points, debug) if return_debug else empty_points

    ped_pts_idx = np.where(in_ped_mask)[0]
    ped_pts_3d = radar_points[ped_pts_idx, :3]
    debug["real_ped_points"] = int(len(ped_pts_idx))

    # Split the pedestrian mask into 2D instances (connected components).
    inst_labels, components = _connected_components_8(ped_mask)
    debug["num_instances"] = int(len(components))

    if len(components) == 0:
        return (empty_points, debug) if return_debug else empty_points

    # 1. Cluster radar points into individual pedestrians using NetworkX (1.5m threshold)
    dist_matrix = np.linalg.norm(ped_pts_3d[:, None, :] - ped_pts_3d[None, :, :], axis=-1)
    adj_matrix = dist_matrix < 1.5

    G = nx.Graph()
    G.add_nodes_from(range(len(ped_pts_idx)))
    # Use only upper-triangular adjacency (no self-loops, no duplicates).
    edges = np.transpose(np.nonzero(np.triu(adj_matrix, k=1)))
    G.add_edges_from(map(tuple, edges.tolist()))

    clusters = list(nx.connected_components(G))

    # Build mapping: local pedestrian-point index -> cluster id.
    pt_to_cluster = {}
    for c_id, cluster_nodes in enumerate(clusters):
        for node in cluster_nodes:
            pt_to_cluster[node] = c_id

    # Determine each cluster's owning pedestrian instance by majority vote of projected points.
    cluster_to_instance = {}
    for c_id, cluster_nodes in enumerate(clusters):
        nodes = np.array(list(cluster_nodes), dtype=np.int32)
        if nodes.size == 0:
            continue
        node_u = u[ped_pts_idx[nodes]]
        node_v = v[ped_pts_idx[nodes]]
        node_valid = (
            (node_u >= 0)
            & (node_u < inst_labels.shape[1])
            & (node_v >= 0)
            & (node_v < inst_labels.shape[0])
        )
        if not np.any(node_valid):
            continue
        inst_ids = inst_labels[node_v[node_valid], node_u[node_valid]]
        inst_ids = inst_ids[inst_ids >= 0]
        if inst_ids.size == 0:
            continue
        counts = np.bincount(inst_ids)
        cluster_to_instance[c_id] = int(np.argmax(counts))

    # Group local radar-point indices per instance via clusters.
    instance_to_local_points = {i: [] for i in range(len(components))}
    for local_idx in range(len(ped_pts_idx)):
        c_id = pt_to_cluster.get(local_idx)
        if c_id is None:
            continue
        inst_id = cluster_to_instance.get(c_id)
        if inst_id is None:
            continue
        instance_to_local_points[inst_id].append(local_idx)

    # 4. Inverse matrices for unprojection
    T_c2r = np.linalg.inv(R0 @ Tr)
    fx, fy = P2[0, 0], P2[1, 1]
    cx, cy = P2[0, 2], P2[1, 2]
    tx, ty = P2[0, 3], P2[1, 3]
    ped_u_all = u[ped_pts_idx]
    ped_v_all = v[ped_pts_idx]
    all_valid_idx = np.where(valid)[0]
    all_u = u[all_valid_idx]
    all_v = v[all_valid_idx]
    all_depth = depth[all_valid_idx]

    virtual_points = []

    # 5. Generate points per pedestrian instance (not per cluster).
    for inst_id, comp_pixels in enumerate(components):
        local_point_indices = np.array(instance_to_local_points.get(inst_id, []), dtype=np.int32)
        n_real = int(len(local_point_indices))
        n_new = max(0, int(target_pts - n_real))
        if n_new == 0:
            debug["per_instance_real_counts"].append(n_real)
            debug["per_instance_virtual_counts"].append(0)
            continue

        inst_v = comp_pixels[:, 0]
        inst_u = comp_pixels[:, 1]

        sampled_pix_idx = np.random.choice(np.arange(len(comp_pixels)), size=n_new, replace=True)
        sampled_u = inst_u[sampled_pix_idx]
        sampled_v = inst_v[sampled_pix_idx]

        if n_real > 0:
            anchor_pool = local_point_indices
            anchor_local_indices = np.random.choice(anchor_pool, size=n_new, replace=True)
            anchor_global_indices = ped_pts_idx[anchor_local_indices]
            anchors = painted_points[anchor_global_indices]
            anchor_z_rect = depth[anchor_global_indices]
        else:
            # No real pedestrian point in this instance: estimate depth from nearest
            # projected radar points (any label) with robust weighted averaging.
            if len(all_valid_idx) == 0:
                debug["per_instance_real_counts"].append(0)
                debug["per_instance_virtual_counts"].append(0)
                continue

            anchors = np.zeros((n_new, painted_points.shape[1]), dtype=np.float32)
            anchor_z_rect = np.zeros((n_new,), dtype=np.float32)

            for i in range(n_new):
                su = float(sampled_u[i])
                sv = float(sampled_v[i])

                d2_all = (all_u.astype(np.float32) - su) ** 2 + (all_v.astype(np.float32) - sv) ** 2
                k_near = min(12, len(d2_all))
                nn = np.argpartition(d2_all, k_near - 1)[:k_near]

                nn_depth = all_depth[nn]
                med = np.median(nn_depth)
                mad = np.median(np.abs(nn_depth - med)) + 1e-3
                inlier = np.abs(nn_depth - med) <= (2.5 * mad)
                if np.any(inlier):
                    nn = nn[inlier]

                nn_d2 = d2_all[nn]
                wts = 1.0 / (np.sqrt(nn_d2) + 1.0)
                wsum = np.sum(wts) + 1e-6

                z_est = np.sum(wts * all_depth[nn]) / wsum
                anchor_z_rect[i] = np.float32(z_est)

                nearest_local = nn[np.argmax(wts)]
                nearest_global = all_valid_idx[nearest_local]
                anchors[i] = painted_points[nearest_global]

            # For empty instances, use the instance's original mask confidence
            # instead of forcing a hard pedestrian score of 1.0.
            inst_sem = np.mean(mask[inst_v, inst_u, :], axis=0).astype(np.float32)
            anchors[:, 7:10] = inst_sem[None, :]

        X_rect = (sampled_u * anchor_z_rect - cx * anchor_z_rect - tx) / fx
        Y_rect = (sampled_v * anchor_z_rect - cy * anchor_z_rect - ty) / fy
        Z_rect = anchor_z_rect

        cam_pts_hom = np.vstack((X_rect, Y_rect, Z_rect, np.ones_like(X_rect)))
        radar_pts_3d = T_c2r @ cam_pts_hom

        v_pts = np.copy(anchors)
        v_pts[:, 0] = radar_pts_3d[0, :]
        v_pts[:, 1] = radar_pts_3d[1, :]
        v_pts[:, 2] = radar_pts_3d[2, :]

        virtual_points.append(v_pts)
        debug["per_instance_real_counts"].append(n_real)
        debug["per_instance_virtual_counts"].append(int(n_new))

    if virtual_points:
        out = np.vstack(virtual_points)
    else:
        out = empty_points

    debug["virtual_ped_points"] = int(len(out))
    if return_debug:
        return out, debug
    return out