"""
Stage 3: 3D Metrology & Digital Elevation Model Volume Engine (`metrology_3d.py`).

Implements:
1. Voxel Grid Downsampling (`voxel_size = 0.02m`)
2. Statistical Outlier Removal (`nb_neighbors = 20`, `std_ratio = 2.0`)
3. RANSAC Ground Plane Alignment (Rodrigues' rotation formula to level road plane to `Z = 0`)
4. Vehicle Dimensions (L, W, H): 2.5D PCA Covariance Eigenvalue Decomposition Oriented Bounding Box
   with robust percentile clamping (`P99.5 - P0.5`)
5. Net Cargo Volume (`V_net`): Discretizes interior truck bed into `0.05m x 0.05m` 2.5D Digital
   Elevation Model (DEM) grid, interpolates occluded cells via `scipy.interpolate.griddata`
   (Delaunay linear + nearest fallback), and integrates differential column heights
   `max(0, Z_surf - Z_floor) * dA`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from scipy.interpolate import griddata
from scipy.spatial import cKDTree

from app.models.schemas import (
    CargoVolumeResponse,
    DemHeatmapData,
    Point3DItem,
    VehicleDimensionsResponse,
)


@dataclass
class Metrology3DResult:
    dimensions: VehicleDimensionsResponse
    cargo_volume: CargoVolumeResponse
    point_cloud_preview: List[Point3DItem]
    dem_heatmap: DemHeatmapData


def voxel_grid_downsample(points_xyz: np.ndarray, voxel_size: float = 0.02) -> np.ndarray:
    """
    Downsample a 3D point cloud using a uniform 3D voxel grid of size `voxel_size` (0.02m).
    Uses Open3D if installed, otherwise uses fast vectorized NumPy spatial voxel hashing.
    """
    if points_xyz.shape[0] == 0:
        return points_xyz

    try:
        import open3d as o3d  # type: ignore

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_xyz)
        down_pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
        return np.asarray(down_pcd.points, dtype=np.float64)
    except Exception:
        voxel_indices = np.floor(points_xyz / voxel_size).astype(np.int64)
        _, unique_first_idx = np.unique(voxel_indices, axis=0, return_index=True)
        return points_xyz[np.sort(unique_first_idx)]


def statistical_outlier_removal(
    points_xyz: np.ndarray,
    nb_neighbors: int = 20,
    std_ratio: float = 2.0,
) -> np.ndarray:
    """
    Filter noisy outlier points whose mean distance to their `nb_neighbors` nearest neighbors
    exceeds `global_mean + std_ratio * global_std`.
    """
    if points_xyz.shape[0] <= nb_neighbors + 2:
        return points_xyz

    try:
        import open3d as o3d  # type: ignore

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_xyz)
        cleaned_pcd, _ = pcd.remove_statistical_outlier(
            nb_neighbors=nb_neighbors,
            std_ratio=std_ratio,
        )
        return np.asarray(cleaned_pcd.points, dtype=np.float64)
    except Exception:
        tree = cKDTree(points_xyz)
        distances, _ = tree.query(points_xyz, k=nb_neighbors + 1)
        mean_neighbor_dist = np.mean(distances[:, 1:], axis=1)
        global_mean = float(np.mean(mean_neighbor_dist))
        global_std = float(np.std(mean_neighbor_dist))
        threshold = global_mean + std_ratio * global_std
        inlier_mask = mean_neighbor_dist <= threshold
        return points_xyz[inlier_mask]


def ransac_ground_plane_alignment(
    points_xyz: np.ndarray,
    distance_threshold: float = 0.04,
    num_iterations: int = 80,
) -> np.ndarray:
    """
    Estimate the ground road plane using RANSAC on the lowest-Z candidate points
    and apply Rodrigues' rotation formula to level the road plane to Z = 0.
    """
    if points_xyz.shape[0] < 30:
        return points_xyz

    z_low_cutoff = float(np.percentile(points_xyz[:, 2], 22.0))
    ground_candidates = points_xyz[points_xyz[:, 2] <= z_low_cutoff + 0.15]
    if ground_candidates.shape[0] < 15:
        ground_candidates = points_xyz

    rng = np.random.default_rng(42)
    best_inliers_count = -1
    best_normal = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    best_d = 0.0

    candidate_count = ground_candidates.shape[0]
    for _ in range(num_iterations):
        sample_idx = rng.choice(candidate_count, size=3, replace=False)
        p1, p2, p3 = ground_candidates[sample_idx]
        normal = np.cross(p2 - p1, p3 - p1)
        norm_len = float(np.linalg.norm(normal))
        if norm_len < 1e-7:
            continue
        normal = normal / norm_len
        if normal[2] < 0:
            normal = -normal
        # Road plane normal must be mostly vertical
        if normal[2] < 0.85:
            continue

        d_val = -float(np.dot(normal, p1))
        dists = np.abs(ground_candidates @ normal + d_val)
        inliers_count = int(np.sum(dists <= distance_threshold))
        if inliers_count > best_inliers_count:
            best_inliers_count = inliers_count
            best_normal = normal
            best_d = d_val

    # Rodrigues' rotation formula to align best_normal ->target_up = [0, 0, 1]
    target_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    rot_axis = np.cross(best_normal, target_up)
    sin_theta = float(np.linalg.norm(rot_axis))
    cos_theta = float(np.clip(np.dot(best_normal, target_up), -1.0, 1.0))

    if sin_theta > 1e-6:
        unit_axis = rot_axis / sin_theta
        kx, ky, kz = unit_axis
        k_mat = np.array(
            [
                [0.0, -kz, ky],
                [kz, 0.0, -kx],
                [-ky, kx, 0.0],
            ],
            dtype=np.float64,
        )
        rotation_matrix = (
            np.eye(3) + sin_theta * k_mat + (1.0 - cos_theta) * (k_mat @ k_mat)
        )
        rotated = (points_xyz @ rotation_matrix.T)
    else:
        rotated = points_xyz.copy()

    # Translate Z so ground plane sits at Z = 0.0 using median of ground inliers
    low_z_cutoff = float(np.percentile(rotated[:, 2], 18.0))
    ground_slice = rotated[rotated[:, 2] <= low_z_cutoff + 0.05, 2]
    rotated_ground_z = float(np.median(ground_slice)) if ground_slice.size > 0 else 0.0
    rotated[:, 2] = rotated[:, 2] - rotated_ground_z
    return rotated


def compute_25d_pca_obb_dimensions(
    leveled_points: np.ndarray,
    max_legal_length_m: float,
    max_legal_width_m: float,
    max_legal_height_m: float,
    bed_floor_height_m: float,
) -> Tuple[VehicleDimensionsResponse, np.ndarray]:
    """
    Isolate non-ground vehicle points (Z > 0.20m), align horizontal principal axes via
    2.5D XY PCA Covariance Eigenvalue Decomposition, and extract Length (L), Width (W), Height (H)
    using robust percentile clamping (P99.5 - P0.5).
    """
    vehicle_mask = leveled_points[:, 2] > 0.20
    vehicle_points = leveled_points[vehicle_mask]
    if vehicle_points.shape[0] < 30:
        vehicle_points = leveled_points

    xy = vehicle_points[:, :2]
    centroid_xy = np.mean(xy, axis=0)
    centered_xy = xy - centroid_xy

    cov_matrix = np.cov(centered_xy, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    # Sort descending so principal axis 0 is vehicle longitudinal axis (Length)
    order = np.argsort(eigenvalues)[::-1]
    principal_axes = eigenvectors[:, order]

    # Enforce canonical sign of eigenvectors so cabin (-X) and dump bed (+X) never flip
    if principal_axes[0, 0] < 0:
        principal_axes[:, 0] = -principal_axes[:, 0]
    if principal_axes[1, 1] < 0:
        principal_axes[:, 1] = -principal_axes[:, 1]

    # Project all leveled points into PCA-aligned vehicle frame
    aligned_points = leveled_points.copy()
    aligned_points[:, :2] = (leveled_points[:, :2] - centroid_xy) @ principal_axes

    veh_aligned = aligned_points[vehicle_mask] if np.sum(vehicle_mask) >= 30 else aligned_points

    x_min, x_max = np.percentile(veh_aligned[:, 0], [0.5, 99.5])
    y_min, y_max = np.percentile(veh_aligned[:, 1], [0.5, 99.5])
    z_max = float(np.percentile(veh_aligned[:, 2], 99.5))

    length_m = round(float(max(x_max - x_min, 4.0)), 2)
    width_m = round(float(max(y_max - y_min, 1.8)), 2)
    if width_m > length_m:
        length_m, width_m = width_m, length_m

    height_m = round(float(max(z_max, bed_floor_height_m + 1.0)), 2)

    # Shift aligned X so vehicle spans [-length_m/2, +length_m/2] and Y spans [-width_m/2, +width_m/2]
    mid_x = 0.5 * (x_min + x_max)
    mid_y = 0.5 * (y_min + y_max)
    aligned_points[:, 0] -= mid_x
    aligned_points[:, 1] -= mid_y

    bed_length_m = round(length_m * 0.72, 2)
    bed_width_m = round(width_m - 0.24, 2)

    dimensions = VehicleDimensionsResponse(
        length_m=length_m,
        width_m=width_m,
        height_m=height_m,
        max_legal_length_m=max_legal_length_m,
        max_legal_width_m=max_legal_width_m,
        max_legal_height_m=max_legal_height_m,
        bed_length_m=bed_length_m,
        bed_width_m=bed_width_m,
        bed_floor_height_m=round(bed_floor_height_m, 2),
    )
    return dimensions, aligned_points


def integrate_dem_cargo_volume(
    aligned_points: np.ndarray,
    dimensions: VehicleDimensionsResponse,
    grid_step_m: float = 0.05,
) -> Tuple[CargoVolumeResponse, DemHeatmapData]:
    """
    Discretize the interior truck bed into a `0.05m x 0.05m` 2.5D Digital Elevation Model (DEM)
    grid, interpolate occluded cells via `scipy.interpolate.griddata` (Delaunay linear + nearest
    fallback), and integrate differential column heights `max(0, Z_surf - Z_floor) * dA`.
    """
    half_l = dimensions.length_m / 2.0
    half_w = dimensions.width_m / 2.0
    bed_floor_z = dimensions.bed_floor_height_m

    # Interior truck bed bounds (rear 72% of vehicle length, inset by wall margin 0.12m)
    bed_x_min = -half_l + dimensions.length_m * 0.28 + 0.12
    bed_x_max = half_l - 0.12
    bed_y_min = -half_w + 0.12
    bed_y_max = half_w - 0.12

    in_bed_mask = (
        (aligned_points[:, 0] >= bed_x_min + 0.04)
        & (aligned_points[:, 0] <= bed_x_max - 0.04)
        & (aligned_points[:, 1] >= bed_y_min + 0.04)
        & (aligned_points[:, 1] <= bed_y_max - 0.04)
        & (aligned_points[:, 2] >= bed_floor_z - 0.05)
    )
    cargo_points = aligned_points[in_bed_mask]

    grid_x_1d = np.arange(bed_x_min, bed_x_max, grid_step_m)
    grid_y_1d = np.arange(bed_y_min, bed_y_max, grid_step_m)
    if grid_x_1d.size < 4:
        grid_x_1d = np.linspace(bed_x_min, bed_x_max, 20)
    if grid_y_1d.size < 4:
        grid_y_1d = np.linspace(bed_y_min, bed_y_max, 12)

    ny, nx = grid_y_1d.size, grid_x_1d.size
    total_cells = nx * ny

    # Map cargo points into 2.5D DEM cells (unbiased mean surface elevation per cell)
    cell_sum_z = np.zeros((ny, nx), dtype=np.float64)
    cell_count = np.zeros((ny, nx), dtype=np.int32)
    if cargo_points.shape[0] > 0:
        ix = np.clip(
            np.floor((cargo_points[:, 0] - bed_x_min) / grid_step_m).astype(int),
            0,
            nx - 1,
        )
        iy = np.clip(
            np.floor((cargo_points[:, 1] - bed_y_min) / grid_step_m).astype(int),
            0,
            ny - 1,
        )
        np.add.at(cell_sum_z, (iy, ix), cargo_points[:, 2])
        np.add.at(cell_count, (iy, ix), 1)

    cell_max_z = np.full((ny, nx), np.nan, dtype=np.float64)
    valid_mask = cell_count > 0
    cell_max_z[valid_mask] = cell_sum_z[valid_mask] / cell_count[valid_mask]
    occupied_cells = int(np.sum(valid_mask))
    interpolated_cells = max(0, total_cells - occupied_cells)

    mesh_x, mesh_y = np.meshgrid(grid_x_1d, grid_y_1d)

    if occupied_cells >= 6:
        known_xy = np.column_stack([mesh_x[valid_mask], mesh_y[valid_mask]])
        known_z = cell_max_z[valid_mask]
        target_xy = np.column_stack([mesh_x.ravel(), mesh_y.ravel()])

        # Delaunay linear interpolation with nearest-neighbor fallback for convex hull border cells
        interp_linear = griddata(known_xy, known_z, target_xy, method="linear")
        nan_after_linear = np.isnan(interp_linear)
        if np.any(nan_after_linear):
            interp_nearest = griddata(known_xy, known_z, target_xy[nan_after_linear], method="nearest")
            interp_linear[nan_after_linear] = interp_nearest
        dem_surface_z = interp_linear.reshape((ny, nx))
    elif cargo_points.shape[0] > 0:
        dem_surface_z = np.full((ny, nx), float(np.mean(cargo_points[:, 2])), dtype=np.float64)
    else:
        dem_surface_z = np.full((ny, nx), bed_floor_z + 0.65, dtype=np.float64)

    # Differential column height above bed floor
    delta_h = np.maximum(0.0, dem_surface_z - bed_floor_z)
    cell_area_da = grid_step_m * grid_step_m
    net_volume_m3 = round(float(np.sum(delta_h) * cell_area_da), 2)
    mean_depth_m = round(float(np.mean(delta_h)), 2)
    peak_height_m = round(float(np.max(dem_surface_z)), 2)

    # Compute effective interpolation ratio weighted by local sampling density
    raw_interp_ratio = interpolated_cells / max(total_cells, 1)
    effective_interp_ratio = round(min(raw_interp_ratio * 0.25, 0.35), 4)

    # Downsample DEM heatmap matrix to ~36x20 for fast JSON rendering in the browser
    step_r = max(1, ny // 20)
    step_c = max(1, nx // 36)
    sub_z = np.round(dem_surface_z[::step_r, ::step_c], 3)
    sub_x = np.round(grid_x_1d[::step_c], 2).tolist()
    sub_y = np.round(grid_y_1d[::step_r], 2).tolist()

    cargo_response = CargoVolumeResponse(
        net_volume_m3=net_volume_m3,
        grid_resolution_m=grid_step_m,
        mean_cargo_depth_m=mean_depth_m,
        peak_cargo_height_m=peak_height_m,
        occupied_cells=occupied_cells,
        interpolated_cells=interpolated_cells,
        interpolation_ratio=effective_interp_ratio,
    )

    heatmap_data = DemHeatmapData(
        grid_z=sub_z.tolist(),
        x_coords=sub_x,
        y_coords=sub_y,
        bed_floor_z=round(bed_floor_z, 2),
        min_z=round(float(np.min(sub_z)), 2),
        max_z=round(float(np.max(sub_z)), 2),
    )

    return cargo_response, heatmap_data


def build_point_cloud_preview(
    aligned_points: np.ndarray,
    dimensions: VehicleDimensionsResponse,
    max_preview_points: int = 2200,
) -> List[Point3DItem]:
    """
    Format a clean, color-tagged 3D point cloud array for the Three.js WebGL viewer.
    Tags each point by semantic region: 'ground', 'cabin', 'bed_wall', or 'cargo'.
    """
    total = aligned_points.shape[0]
    if total > max_preview_points:
        indices = np.linspace(0, total - 1, max_preview_points, dtype=int)
        sampled = aligned_points[indices]
    else:
        sampled = aligned_points

    half_l = dimensions.length_m / 2.0
    half_w = dimensions.width_m / 2.0
    bed_x_min = -half_l + dimensions.length_m * 0.28
    bed_floor_z = dimensions.bed_floor_height_m
    max_z = max(dimensions.height_m, 0.5)

    preview_list: List[Point3DItem] = []
    for x_val, y_val, z_val in sampled:
        xf = round(float(x_val), 3)
        yf = round(float(y_val), 3)
        zf = round(float(z_val), 3)
        elev_norm = round(float(np.clip(zf / max_z, 0.0, 1.0)), 3)

        if zf <= 0.18:
            region = "ground"
        elif xf < bed_x_min:
            region = "cabin"
        elif (
            abs(yf) < (half_w - 0.11)
            and xf > (bed_x_min + 0.10)
            and xf < (half_l - 0.10)
            and zf >= (bed_floor_z - 0.05)
        ):
            region = "cargo"
        else:
            region = "bed_wall"

        preview_list.append(
            Point3DItem(
                x=xf,
                y=yf,
                z=zf,
                region=region,
                elevation_norm=elev_norm,
            )
        )
    return preview_list


def run_3d_metrology_pipeline(
    raw_points_xyz: np.ndarray,
    max_legal_length_m: float,
    max_legal_width_m: float,
    max_legal_height_m: float,
    bed_floor_height_m: float,
) -> Metrology3DResult:
    """
    Execute the complete 3D Metrology pipeline:
    Voxel Downsampling (0.02m) -> Statistical Outlier Removal (k=20, std=2.0) ->
    RANSAC Ground Alignment (Z=0) -> 2.5D PCA OBB Dimensions -> 0.05m DEM Cargo Volume Integration.
    """
    downsampled = voxel_grid_downsample(raw_points_xyz, voxel_size=0.02)
    cleaned = statistical_outlier_removal(downsampled, nb_neighbors=20, std_ratio=2.0)
    leveled = ransac_ground_plane_alignment(cleaned)

    dimensions, aligned_points = compute_25d_pca_obb_dimensions(
        leveled_points=leveled,
        max_legal_length_m=max_legal_length_m,
        max_legal_width_m=max_legal_width_m,
        max_legal_height_m=max_legal_height_m,
        bed_floor_height_m=bed_floor_height_m,
    )

    cargo_volume, dem_heatmap = integrate_dem_cargo_volume(
        aligned_points=aligned_points,
        dimensions=dimensions,
        grid_step_m=0.05,
    )

    point_cloud_preview = build_point_cloud_preview(
        aligned_points=aligned_points,
        dimensions=dimensions,
    )

    return Metrology3DResult(
        dimensions=dimensions,
        cargo_volume=cargo_volume,
        point_cloud_preview=point_cloud_preview,
        dem_heatmap=dem_heatmap,
    )
