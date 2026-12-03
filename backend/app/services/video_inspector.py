"""
Video Gate Inspection Engine (`video_inspector.py`).

Processes real industrial gate camera video streams (`.mp4`, `.webm`, `.avi`, `.mov`, `.mkv`):
1. Builds a Temporal Median Static Background Model to separate moving trucks from the fixed gate scene.
2. Scans frames across the video to track the moving dump truck crossing the Virtual Gate Inspection Zone.
3. Scores every candidate frame by gate-line centering, vehicle completeness, bounding-box scale, and
   Laplacian sharpness to select the optimal Best Keyframe + a 6-frame temporal crossing sequence.
4. Runs Multi-Frame 2D-to-3D Metrology across the tracked keyframes to compute temporally stabilized
   Cargo Volume (m³), Net/Gross Mass (tons & kg), and Gravitational Weight Force (kN) with ±σ spread.
5. Renders a browser-playable VP80 `.webm` Annotated Gate Video with live virtual gate trigger line,
   tracked truck bounding box, estimated speed (km/h), and real-time Volume/Mass/Weight HUD overlay.
"""

from __future__ import annotations

import base64
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.core.database import save_inspection_record
from app.core.reference_store import get_axle_spec_by_count
from app.models.schemas import (
    InspectionFullResponse,
    VideoInspectionTelemetry,
    VideoTrackedFrameItem,
)
from app.services.depth_reconstructor import reconstruct_3d_point_cloud
from app.services.metrology_3d import run_3d_metrology_pipeline
from app.services.vision_segmenter import segment_truck_and_cargo
from app.services.weight_validator import evaluate_weight_and_compliance


BACKEND_ROOT = Path(__file__).resolve().parents[2]
ANNOTATED_VIDEOS_DIR = BACKEND_ROOT / "static" / "annotated_videos"


@dataclass
class TrackedCandidate:
    frame_index: int
    timestamp_sec: float
    frame_bgr: np.ndarray
    truck_bbox_px: Tuple[int, int, int, int]
    centroid_x: float
    gate_zone_score: float


def encode_thumbnail_jpeg_b64(frame_bgr: np.ndarray, max_width: int = 360) -> str:
    """Resize and encode an annotated video frame into a compact base64 JPEG data URL."""
    h, w = frame_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        frame_bgr = cv2.resize(frame_bgr, (max_width, max(60, int(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def encode_frame_png_bytes(frame_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", frame_bgr)
    if not ok:
        raise ValueError("Failed to encode video frame.")
    return buf.tobytes()


def read_sampled_frames_sequential(
    video_path: Path,
    target_indices: List[int],
) -> Dict[int, np.ndarray]:
    """
    Read all target frame indices in ONE single sequential forward pass (`cap.grab()`/`cap.retrieve()`)
    instead of slow random `CAP_PROP_POS_FRAMES` seeks on WebM/VP8/H264 streams (5-8x faster).
    """
    wanted = set(target_indices)
    max_target = max(target_indices) if target_indices else 0
    results: Dict[int, np.ndarray] = {}

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return results

    current_idx = 0
    while current_idx <= max_target and len(results) < len(wanted):
        if current_idx in wanted:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            results[current_idx] = frame
        else:
            if not cap.grab():
                break
        current_idx += 1

    cap.release()
    return results


def build_temporal_median_background(
    sampled_frames: Dict[int, np.ndarray],
    work_size: Tuple[int, int],
) -> np.ndarray:
    """Compute a robust static background image using temporal median across already-decoded frames."""
    keys = sorted(sampled_frames.keys())
    step = max(1, len(keys) // 16)
    bg_frames = [
        cv2.resize(sampled_frames[k], work_size, interpolation=cv2.INTER_AREA)
        for k in keys[::step]
    ]
    if not bg_frames:
        raise ValueError("Could not build median background from decoded video frames.")
    return np.median(np.stack(bg_frames, axis=0), axis=0).astype(np.uint8)


def detect_moving_truck_bbox(
    frame_small: np.ndarray,
    median_bg_small: np.ndarray,
    full_w: int,
    full_h: int,
) -> Tuple[Tuple[int, int, int, int], float, bool]:
    """
    Isolate the largest coherent moving vehicle contour via background subtraction
    and morphological closing. Returns (bbox_in_full_frame, motion_area_ratio, motion_detected).
    """
    small_h, small_w = frame_small.shape[:2]
    diff = cv2.absdiff(frame_small, median_bg_small)
    gray_diff = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray_diff, (7, 7), 0)

    # Adaptive threshold that ignores subtle leaf/camera jitter
    thresh_val = max(24.0, float(np.percentile(blurred, 88.0)))
    _, fg_mask = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (23, 15))
    fg_clean = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel_open)
    fg_clean = cv2.morphologyEx(fg_clean, cv2.MORPH_CLOSE, kernel_close)

    contours, _ = cv2.findContours(fg_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_box_small: Optional[Tuple[int, int, int, int]] = None
    best_area = 0.0

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = float(w * h)
        if area > best_area and w >= small_w * 0.16 and h >= small_h * 0.12:
            best_area = area
            best_box_small = (x, y, x + w, y + h)

    if best_box_small is None:
        bx1 = int(full_w * 0.16)
        by1 = int(full_h * 0.24)
        bx2 = int(full_w * 0.84)
        by2 = int(full_h * 0.80)
        return (bx1, by1, bx2, by2), 0.05, False

    sx = full_w / float(small_w)
    sy = full_h / float(small_h)
    x1 = max(4, int(best_box_small[0] * sx))
    y1 = max(4, int(best_box_small[1] * sy))
    x2 = min(full_w - 4, int(best_box_small[2] * sx))
    y2 = min(full_h - 4, int(best_box_small[3] * sy))
    area_ratio = best_area / max(float(small_w * small_h), 1.0)
    return (x1, y1, x2, y2), area_ratio, True


def draw_gate_video_hud(
    frame_bgr: np.ndarray,
    truck_bbox: Tuple[int, int, int, int],
    timestamp_sec: float,
    frame_index: int,
    plate_number: str,
    volume_m3: float,
    net_mass_tons: float,
    gross_mass_tons: float,
    gross_weight_kn: float,
    material_name: str,
    compliance_status: str,
    speed_kmh: float,
    is_best: bool = False,
) -> np.ndarray:
    """Overlay the Virtual Gate Laser Trigger Line, Tracked Truck Box, and real-time Metrology HUD."""
    annotated = frame_bgr.copy()
    h, w = annotated.shape[:2]
    tx1, ty1, tx2, ty2 = truck_bbox

    # Virtual Gate Inspection Zone & Center Laser Trigger Line
    gate_x = w // 2
    cv2.line(annotated, (gate_x, 0), (gate_x, h), (255, 220, 40), 2, lineType=cv2.LINE_AA)
    cv2.putText(
        annotated,
        "VIRTUAL GATE LASER LINE",
        (max(8, gate_x - 105), 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 230, 80),
        2,
        cv2.LINE_AA,
    )

    # Tracked Truck Bounding Box & Corner Reticles
    box_color = (60, 235, 110) if compliance_status == "PASS_AUTO_GRN" else (60, 75, 250)
    cv2.rectangle(annotated, (tx1, ty1), (tx2, ty2), box_color, 3 if is_best else 2)

    cx = (tx1 + tx2) // 2
    cy = (ty1 + ty2) // 2
    cv2.circle(annotated, (cx, cy), 5, (0, 220, 255), -1)

    tag_text = (
        f"TRUCK TRACK #01 | {plate_number} | {speed_kmh:.1f} km/h"
        + (" [BEST GATE FRAME]" if is_best else "")
    )
    (tw, th), _ = cv2.getTextSize(tag_text, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
    tag_x = max(6, min(w - tw - 14, tx1))
    tag_y = max(th + 34, ty1 - 8)
    cv2.rectangle(annotated, (tag_x, tag_y - th - 8), (tag_x + tw + 12, tag_y + 4), (20, 28, 42), -1)
    cv2.putText(
        annotated,
        tag_text,
        (tag_x + 6, tag_y - 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (90, 240, 255),
        1,
        cv2.LINE_AA,
    )

    # Bottom Industrial Telemetry Bar
    bar_h = 68
    overlay_bar = annotated.copy()
    cv2.rectangle(overlay_bar, (0, h - bar_h), (w, h), (12, 18, 30), -1)
    cv2.addWeighted(overlay_bar, 0.78, annotated, 0.22, 0, annotated)

    line1 = (
        f"t={timestamp_sec:05.2f}s (F#{frame_index}) | MAT: {material_name} | "
        f"VOL: {volume_m3:.2f} m3"
    )
    line2 = (
        f"MASS: Net {net_mass_tons:.2f}t / GVW {gross_mass_tons:.2f}t | "
        f"WEIGHT FORCE: {gross_weight_kn:.1f} kN | STATUS: {compliance_status}"
    )
    cv2.putText(annotated, line1, (14, h - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 240, 255), 1, cv2.LINE_AA)
    cv2.putText(annotated, line2, (14, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.52, box_color, 2, cv2.LINE_AA)
    return annotated


def render_annotated_gate_webm(
    video_path: Path,
    inspection_id: str,
    candidate_map: Dict[int, TrackedCandidate],
    best_frame_index: int,
    plate_number: str,
    volume_m3: float,
    net_mass_tons: float,
    gross_mass_tons: float,
    gross_weight_kn: float,
    material_name: str,
    compliance_status: str,
    speed_kmh: float,
    fps: float,
    total_frames: int,
) -> Optional[str]:
    """
    Generate a smooth, lightweight browser-playable VP80 `.webm` annotated gate video
    focused around the truck's gate crossing window (up to ~75 frames @ 12 FPS).
    """
    ANNOTATED_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    out_filename = f"{inspection_id}_annotated.webm"
    out_path = ANNOTATED_VIDEOS_DIR / out_filename

    sorted_keys = sorted(candidate_map.keys())
    start_f = max(0, sorted_keys[0] - int(fps * 1.0)) if sorted_keys else 0
    end_f = min(total_frames - 1, sorted_keys[-1] + int(fps * 1.0)) if sorted_keys else total_frames - 1
    if end_f <= start_f:
        start_f, end_f = 0, max(1, total_frames - 1)

    target_frame_count = min(48, max(16, end_f - start_f + 1))
    frame_indices = [int(i) for i in np.linspace(start_f, end_f, target_frame_count, dtype=int)]
    decoded_clip = read_sampled_frames_sequential(video_path, frame_indices)
    if not decoded_clip:
        return None

    first_frame = decoded_clip[min(decoded_clip.keys())]
    fh, fw = first_frame.shape[:2]
    if fw >= fh:
        out_w = 640
        out_h = max(240, int(640 * fh / max(fw, 1)) // 2 * 2)
    else:
        out_h = 540
        out_w = max(240, int(540 * fw / max(fh, 1)) // 2 * 2)

    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"vp80"),
        10.0,
        (out_w, out_h),
    )
    if not writer.isOpened():
        return None

    def lookup_bbox(f_idx: int, orig_w: int, orig_h: int) -> Tuple[int, int, int, int]:
        if not sorted_keys:
            return (int(out_w * 0.18), int(out_h * 0.25), int(out_w * 0.82), int(out_h * 0.78))
        nearest_k = min(sorted_keys, key=lambda k: abs(k - f_idx))
        bx1, by1, bx2, by2 = candidate_map[nearest_k].truck_bbox_px
        sx = out_w / max(float(orig_w), 1.0)
        sy = out_h / max(float(orig_h), 1.0)
        return (int(bx1 * sx), int(by1 * sy), int(bx2 * sx), int(by2 * sy))

    for f_idx in sorted(decoded_clip.keys()):
        frame = decoded_clip[f_idx]
        orig_h, orig_w = frame.shape[:2]
        resized = cv2.resize(frame, (out_w, out_h), interpolation=cv2.INTER_AREA)
        bbox_scaled = lookup_bbox(f_idx, orig_w, orig_h)
        is_best = abs(f_idx - best_frame_index) <= max(2, int(fps * 0.15))

        annotated = draw_gate_video_hud(
            frame_bgr=resized,
            truck_bbox=bbox_scaled,
            timestamp_sec=round(float(f_idx) / max(fps, 1.0), 2),
            frame_index=f_idx,
            plate_number=plate_number,
            volume_m3=volume_m3,
            net_mass_tons=net_mass_tons,
            gross_mass_tons=gross_mass_tons,
            gross_weight_kn=gross_weight_kn,
            material_name=material_name,
            compliance_status=compliance_status,
            speed_kmh=speed_kmh,
            is_best=is_best,
        )
        writer.write(annotated)

    writer.release()
    if out_path.exists() and out_path.stat().st_size > 2000:
        return f"/static/annotated_videos/{out_filename}"
    return None


def inspect_truck_video_stream(
    video_path: Path,
    video_filename: str,
    source_video_url: Optional[str] = None,
    top_cargo_image_bytes: Optional[bytes] = None,
    plate_number: str = "29H-482.19",
    axle_override: Optional[int] = None,
    bed_floor_height: Optional[float] = None,
    material_hint: Optional[str] = None,
    sample_id: Optional[str] = None,
) -> InspectionFullResponse:
    """
    Complete Video-Input Gate Inspection Pipeline:
    Video Stream -> Median Background Subtraction -> Moving Truck Tracking ->
    Best Gate-Crossing Keyframe + Multi-Frame Stabilization -> 2D-to-3D Monocular Depth ->
    2.5D DEM Volume (m³) -> Mass (tons/kg) & Gravitational Weight Force (kN) ->
    Compliance Audit & SAP ERP GRN + Playable Annotated Gate Video (.webm).
    """
    t_start = time.perf_counter()
    inspection_id = f"VID-{uuid.uuid4().hex[:8].upper()}"
    timestamp_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Unable to open video file: {video_filename}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if fps <= 1.0 or fps > 120.0:
        fps = 24.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    full_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    full_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    cap.release()

    if total_frames <= 0:
        raise ValueError("Uploaded video contains 0 readable frames.")
    duration_sec = round(total_frames / max(fps, 1.0), 2)

    work_w = 320
    work_h = max(120, int(work_w * full_h / max(full_w, 1)))

    # Single-pass sequential decode of 36 evenly spaced frames (no slow WebM random seeks!)
    num_scan = min(36, total_frames)
    scan_indices = [int(i) for i in np.linspace(0, max(total_frames - 1, 0), num_scan, dtype=int)]
    decoded_scan = read_sampled_frames_sequential(video_path, scan_indices)
    if not decoded_scan:
        raise ValueError("No valid video frames could be decoded.")

    median_bg = build_temporal_median_background(decoded_scan, (work_w, work_h))
    candidates: List[TrackedCandidate] = []

    for f_idx in sorted(decoded_scan.keys()):
        frame = decoded_scan[f_idx]
        small = cv2.resize(frame, (work_w, work_h), interpolation=cv2.INTER_AREA)
        bbox_px, area_ratio, motion_detected = detect_moving_truck_bbox(small, median_bg, full_w, full_h)
        tx1, ty1, tx2, ty2 = bbox_px
        cx_norm = 0.5 * (tx1 + tx2) / max(float(full_w), 1.0)

        # Gate Zone Scoring: strongly prioritize frames with real detected moving truck + centered crossing
        centering = max(0.0, 1.0 - abs(cx_norm - 0.5) * 2.0)
        border_ok = 1.0 if (tx1 > full_w * 0.03 and tx2 < full_w * 0.97) else 0.55
        area_score = min(1.0, area_ratio / 0.25)
        gray_roi = cv2.cvtColor(
            small[int(ty1 * work_h / full_h) : max(1, int(ty2 * work_h / full_h)),
                  int(tx1 * work_w / full_w) : max(1, int(tx2 * work_w / full_w))],
            cv2.COLOR_BGR2GRAY,
        )
        sharpness = min(1.0, float(np.var(cv2.Laplacian(gray_roi, cv2.CV_64F))) / 400.0) if gray_roi.size > 16 else 0.5

        motion_bonus = 0.45 if motion_detected else 0.0
        gate_score = round(
            motion_bonus + 0.25 * centering + 0.12 * border_ok + 0.13 * area_score + 0.05 * sharpness,
            4,
        )
        candidates.append(
            TrackedCandidate(
                frame_index=f_idx,
                timestamp_sec=round(f_idx / max(fps, 1.0), 2),
                frame_bgr=frame,
                truck_bbox_px=bbox_px,
                centroid_x=cx_norm * full_w,
                gate_zone_score=gate_score,
            )
        )

    if not candidates:
        raise ValueError("No valid video frames could be analyzed.")

    # Select Best Gate-Crossing Keyframe + up to 6 sequential tracked keyframes spanning the gate pass
    best_idx_in_list = int(np.argmax([c.gate_zone_score for c in candidates]))
    best_cand = candidates[best_idx_in_list]

    half_win = 3
    win_start = max(0, best_idx_in_list - half_win)
    win_end = min(len(candidates), win_start + 6)
    win_start = max(0, win_end - 6)
    selected_window = candidates[win_start:win_end]

    # Estimate truck travel direction & gate crossing speed (km/h)
    cabin_side = "left"
    est_speed_kmh = 14.5
    if len(selected_window) >= 2:
        dx_px = selected_window[-1].centroid_x - selected_window[0].centroid_x
        dt_sec = max(selected_window[-1].timestamp_sec - selected_window[0].timestamp_sec, 0.25)
        cabin_side = "right" if dx_px > 12.0 else "left"
        truck_w_px = max(best_cand.truck_bbox_px[2] - best_cand.truck_bbox_px[0], 80)
        # Approximate scale: nominal 9.5m truck spans truck_w_px pixels
        meters_per_px = 9.5 / float(truck_w_px)
        speed_m_s = abs(dx_px) * meters_per_px / dt_sec
        est_speed_kmh = round(float(np.clip(speed_m_s * 3.6, 5.0, 42.0)), 1)

    # Primary high-resolution 8-stage 2D-to-3D pipeline on Best Gate-Crossing Keyframe
    best_frame_bytes = encode_frame_png_bytes(best_cand.frame_bgr)
    seg_best = segment_truck_and_cargo(
        side_image_bytes=best_frame_bytes,
        top_cargo_image_bytes=top_cargo_image_bytes,
        axle_override=axle_override,
        override_truck_bbox_px=best_cand.truck_bbox_px,
        override_cabin_side=cabin_side,
    )

    axle_spec = get_axle_spec_by_count(seg_best.detected_axle_count)
    effective_floor = bed_floor_height if bed_floor_height is not None else axle_spec.default_bed_floor_height_m

    reconstructed_best = reconstruct_3d_point_cloud(
        side_image_bytes=best_frame_bytes,
        segmentation=seg_best,
        bed_floor_override=effective_floor,
    )
    metrology_best = run_3d_metrology_pipeline(
        raw_points_xyz=reconstructed_best.points_xyz,
        max_legal_length_m=axle_spec.max_length_m,
        max_legal_width_m=axle_spec.max_width_m,
        max_legal_height_m=axle_spec.max_height_m,
        bed_floor_height_m=reconstructed_best.bed_floor_height_m,
    )

    # Multi-Frame Temporal Stabilization across the selected gate-crossing sequence
    tracked_frame_items: List[VideoTrackedFrameItem] = []
    frame_volumes: List[float] = []
    frame_net_masses: List[float] = []

    # First evaluate material & density on the best keyframe (or uploaded top_cargo_image)
    prelim_validation = evaluate_weight_and_compliance(
        inspection_id=inspection_id,
        timestamp_iso=timestamp_iso,
        plate_number=plate_number,
        axle_count=seg_best.detected_axle_count,
        mask_confidence=seg_best.mask_confidence,
        cargo_crop_bgr=seg_best.cargo_crop_bgr,
        dimensions=metrology_best.dimensions,
        cargo_volume=metrology_best.cargo_volume,
        material_hint=material_hint,
    )
    eff_density = prelim_validation.material.effective_density_t_m3

    for cand in selected_window:
        is_best = cand.frame_index == best_cand.frame_index
        if is_best:
            f_vol = metrology_best.cargo_volume.net_volume_m3
        else:
            f_bytes = encode_frame_png_bytes(cand.frame_bgr)
            f_seg = segment_truck_and_cargo(
                side_image_bytes=f_bytes,
                top_cargo_image_bytes=top_cargo_image_bytes,
                axle_override=seg_best.detected_axle_count,
                override_truck_bbox_px=cand.truck_bbox_px,
                override_cabin_side=cabin_side,
            )
            f_rec = reconstruct_3d_point_cloud(
                side_image_bytes=f_bytes,
                segmentation=f_seg,
                bed_floor_override=effective_floor,
            )
            f_met = run_3d_metrology_pipeline(
                raw_points_xyz=f_rec.points_xyz,
                max_legal_length_m=axle_spec.max_length_m,
                max_legal_width_m=axle_spec.max_width_m,
                max_legal_height_m=axle_spec.max_height_m,
                bed_floor_height_m=effective_floor,
            )
            f_vol = f_met.cargo_volume.net_volume_m3

        f_net_t = round(f_vol * eff_density, 2)
        f_gross_t = round(f_net_t + axle_spec.tare_weight_tons, 2)
        f_gross_kn = round(f_gross_t * 9.81, 2)

        frame_volumes.append(f_vol)
        frame_net_masses.append(f_net_t)

        hud_thumb = draw_gate_video_hud(
            frame_bgr=cand.frame_bgr,
            truck_bbox=cand.truck_bbox_px,
            timestamp_sec=cand.timestamp_sec,
            frame_index=cand.frame_index,
            plate_number=plate_number,
            volume_m3=f_vol,
            net_mass_tons=f_net_t,
            gross_mass_tons=f_gross_t,
            gross_weight_kn=f_gross_kn,
            material_name=prelim_validation.material.display_name,
            compliance_status=prelim_validation.compliance.status,
            speed_kmh=est_speed_kmh,
            is_best=is_best,
        )

        tracked_frame_items.append(
            VideoTrackedFrameItem(
                frame_index=cand.frame_index,
                timestamp_sec=cand.timestamp_sec,
                thumbnail_base64=encode_thumbnail_jpeg_b64(hud_thumb, max_width=380),
                truck_bbox_px=list(cand.truck_bbox_px),
                est_volume_m3=f_vol,
                est_net_mass_tons=f_net_t,
                est_gross_mass_tons=f_gross_t,
                est_gross_weight_kn=f_gross_kn,
                gate_zone_score=cand.gate_zone_score,
                is_best_keyframe=is_best,
            )
        )

    # Temporally stabilized final Volume = median across tracked gate-crossing frames
    stabilized_vol = round(float(np.median(frame_volumes)), 2)
    vol_std = round(float(np.std(frame_volumes)), 3) if len(frame_volumes) > 1 else 0.0
    mass_std = round(float(np.std(frame_net_masses)), 3) if len(frame_net_masses) > 1 else 0.0

    metrology_best.cargo_volume.net_volume_m3 = stabilized_vol
    final_validation = evaluate_weight_and_compliance(
        inspection_id=inspection_id,
        timestamp_iso=timestamp_iso,
        plate_number=plate_number,
        axle_count=seg_best.detected_axle_count,
        mask_confidence=seg_best.mask_confidence,
        cargo_crop_bgr=seg_best.cargo_crop_bgr,
        dimensions=metrology_best.dimensions,
        cargo_volume=metrology_best.cargo_volume,
        material_hint=material_hint,
    )

    candidate_map = {c.frame_index: c for c in candidates}
    annotated_video_url = render_annotated_gate_webm(
        video_path=video_path,
        inspection_id=inspection_id,
        candidate_map=candidate_map,
        best_frame_index=best_cand.frame_index,
        plate_number=plate_number,
        volume_m3=stabilized_vol,
        net_mass_tons=final_validation.weight.net_payload_tons,
        gross_mass_tons=final_validation.weight.gross_vehicle_weight_tons,
        gross_weight_kn=final_validation.weight.gross_weight_force_kn,
        material_name=final_validation.material.display_name,
        compliance_status=final_validation.compliance.status,
        speed_kmh=est_speed_kmh,
        fps=fps,
        total_frames=total_frames,
    )

    video_telemetry = VideoInspectionTelemetry(
        video_filename=video_filename,
        source_video_url=source_video_url,
        annotated_video_url=annotated_video_url,
        fps=round(fps, 1),
        total_frames=total_frames,
        duration_sec=duration_sec,
        frame_width=full_w,
        frame_height=full_h,
        frames_analyzed=len(candidates),
        best_frame_index=best_cand.frame_index,
        best_timestamp_sec=best_cand.timestamp_sec,
        estimated_speed_kmh=est_speed_kmh,
        volume_std_m3=vol_std,
        mass_std_tons=mass_std,
        tracked_frames=tracked_frame_items,
    )

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 1)

    full_response = InspectionFullResponse(
        inspection_id=inspection_id,
        timestamp_iso=timestamp_iso,
        sample_id=sample_id,
        plate_number=plate_number,
        input_mode="video",
        depth_source=f"Video Multi-Frame 2D-to-3D ({len(selected_window)} frames • {reconstructed_best.depth_source})",
        annotated_image_base64=seg_best.annotated_image_base64,
        cargo_crop_base64=seg_best.cargo_crop_base64,
        dimensions=metrology_best.dimensions,
        cargo_volume=metrology_best.cargo_volume,
        material=final_validation.material,
        weight=final_validation.weight,
        compliance=final_validation.compliance,
        point_cloud_preview=metrology_best.point_cloud_preview,
        dem_heatmap=metrology_best.dem_heatmap,
        erp_grn_receipt=final_validation.erp_grn_receipt,
        ground_truth=None,
        video_telemetry=video_telemetry,
        processing_time_ms=elapsed_ms,
    )

    save_inspection_record(full_response)
    return full_response
