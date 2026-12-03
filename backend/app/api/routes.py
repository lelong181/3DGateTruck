"""
FastAPI REST API Endpoints for the AI 3D Gate Truck Inspection System (`app/api/routes.py`).
"""

from __future__ import annotations

import csv
import io
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import cv2
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse

from app.core.database import (
    fetch_history_with_metrics,
    save_inspection_record,
)
from app.core.reference_store import (
    MATERIAL_REFERENCE_STORE,
    get_axle_spec_by_count,
    list_all_materials,
    list_all_vehicle_specs,
)
from app.models.schemas import (
    GroundTruthComparison,
    HistoryListResponse,
    InspectionFullResponse,
    SampleTruckItem,
    VideoSampleItem,
)
from app.services.depth_reconstructor import reconstruct_3d_point_cloud
from app.services.metrology_3d import run_3d_metrology_pipeline
from app.services.video_inspector import inspect_truck_video_stream
from app.services.vision_segmenter import segment_truck_and_cargo
from app.services.weight_validator import evaluate_weight_and_compliance


PROJECT_ROOT = Path(__file__).resolve().parents[3]
BENCHMARK_CSV_PATH = PROJECT_ROOT / "data" / "processed" / "truck_ground_truth.csv"
VIDEO_SAMPLES_DIR = PROJECT_ROOT / "data" / "samples" / "videos"
UPLOADED_VIDEOS_DIR = PROJECT_ROOT / "backend" / "static" / "uploaded_videos"

PRELOADED_VIDEO_SPECS: Dict[str, Dict[str, object]] = {
    "VID-001": {
        "filename": "VID-001_coal_dump_truck.webm",
        "title": "Overpass Gate Camera — Heavy Coal Dump Trucks Passing",
        "plate_number": "14C-882.41",
        "axle_count": 4,
        "material_type": "anthracite_coal",
        "cargo_ref_img": "data/samples/GATE-005_cargo.jpg",
        "description": "Real elevated gate camera capturing loaded anthracite coal dump trucks crossing the haul lane.",
    },
    "VID-002": {
        "filename": "VID-002_quarry_dump_truck.webm",
        "title": "Factory Checkpoint Gate — Quarry Rock Dump Truck Crossing",
        "plate_number": "29H-719.05",
        "axle_count": 3,
        "material_type": "crushed_stone",
        "cargo_ref_img": "data/samples/GATE-002_cargo.jpg",
        "description": "Real fixed security gatehouse camera recording a heavy crushed-stone dump truck entering the checkpoint.",
    },
    "VID-003": {
        "filename": "VID-003_gravel_dump_truck.webm",
        "title": "Quarry Loading Bay — Gravel & Sand Tipper Truck",
        "plate_number": "37C-409.62",
        "axle_count": 3,
        "material_type": "graded_gravel",
        "cargo_ref_img": "data/samples/GATE-004_cargo.jpg",
        "description": "Real construction quarry video of a bulk gravel/sand tipper truck being loaded prior to gate dispatch.",
    },
}

router = APIRouter(prefix="/api/v1", tags=["3D Gate Truck Inspection"])


def load_benchmark_samples_map() -> Dict[str, Dict[str, str]]:
    """Read `data/processed/truck_ground_truth.csv` into a dictionary keyed by `sample_id`."""
    if not BENCHMARK_CSV_PATH.exists():
        return {}

    samples_map: Dict[str, Dict[str, str]] = {}
    with BENCHMARK_CSV_PATH.open("r", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        for row in reader:
            sid = row.get("sample_id", "").strip()
            if sid:
                samples_map[sid] = row
    return samples_map


def execute_inspection_pipeline(
    side_image_bytes: bytes,
    top_cargo_image_bytes: Optional[bytes] = None,
    point_cloud_bytes: Optional[bytes] = None,
    point_cloud_filename: Optional[str] = None,
    plate_number: str = "29H-482.19",
    axle_override: Optional[int] = None,
    bed_floor_height: Optional[float] = None,
    material_hint: Optional[str] = None,
    sample_meta: Optional[Dict[str, str]] = None,
) -> InspectionFullResponse:
    """
    Execute the complete 8-stage 2D-to-3D Computer Vision & Metrology Pipeline
    and persist the result to SQLite.
    """
    t_start = time.perf_counter()
    inspection_id = f"INSP-{uuid.uuid4().hex[:8].upper()}"
    timestamp_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    # Stage 1: 2D Vision Segmentation (Cabin, Bed, Axles, Cargo Surface)
    seg_result = segment_truck_and_cargo(
        side_image_bytes=side_image_bytes,
        top_cargo_image_bytes=top_cargo_image_bytes,
        axle_override=axle_override,
        sample_id=sample_meta.get("sample_id") if sample_meta else None,
    )

    axle_spec = get_axle_spec_by_count(seg_result.detected_axle_count)
    effective_bed_floor = (
        bed_floor_height
        if bed_floor_height is not None
        else axle_spec.default_bed_floor_height_m
    )

    # Stage 2: 3D Point Cloud Reconstruction (LiDAR .bin/.ply/16-bit PNG or 2D Monocular Depth Fallback)
    reconstructed = reconstruct_3d_point_cloud(
        side_image_bytes=side_image_bytes,
        segmentation=seg_result,
        point_cloud_bytes=point_cloud_bytes,
        point_cloud_filename=point_cloud_filename,
        bed_floor_override=effective_bed_floor,
    )

    # Stage 3: 3D Metrology (Voxel Downsampling, Outlier Removal, RANSAC Ground Alignment, 2.5D PCA OBB, DEM Volume)
    metrology = run_3d_metrology_pipeline(
        raw_points_xyz=reconstructed.points_xyz,
        max_legal_length_m=axle_spec.max_length_m,
        max_legal_width_m=axle_spec.max_width_m,
        max_legal_height_m=axle_spec.max_height_m,
        bed_floor_height_m=reconstructed.bed_floor_height_m,
    )

    # Stage 4: Material Classification, Density & Weight Estimation, Compliance Validation, ERP GRN
    validation = evaluate_weight_and_compliance(
        inspection_id=inspection_id,
        timestamp_iso=timestamp_iso,
        plate_number=plate_number,
        axle_count=seg_result.detected_axle_count,
        mask_confidence=seg_result.mask_confidence,
        cargo_crop_bgr=seg_result.cargo_crop_bgr,
        dimensions=metrology.dimensions,
        cargo_volume=metrology.cargo_volume,
        material_hint=material_hint,
    )

    # Compute Ground Truth comparison if associated with a benchmark sample
    gt_comparison: Optional[GroundTruthComparison] = None
    sample_id: Optional[str] = None
    if sample_meta is not None:
        sample_id = sample_meta.get("sample_id")
        gt_len = float(sample_meta.get("gt_length_m", 0.0))
        gt_wid = float(sample_meta.get("gt_width_m", 0.0))
        gt_hei = float(sample_meta.get("gt_height_m", 0.0))
        gt_vol = float(sample_meta.get("gt_cargo_volume_m3", 0.0))
        gt_net_w = float(sample_meta.get("gt_net_weight_tons", 0.0))
        gt_gvw = float(sample_meta.get("gt_gross_weight_tons", 0.0))

        len_err = round(abs(metrology.dimensions.length_m - gt_len), 3)
        vol_err = round(abs(metrology.cargo_volume.net_volume_m3 - gt_vol), 3)
        vol_ape = round((vol_err / max(gt_vol, 0.01)) * 100.0, 2)
        w_err = round(abs(validation.weight.gross_vehicle_weight_tons - gt_gvw), 3)
        w_ape = round((w_err / max(gt_gvw, 0.01)) * 100.0, 2)

        gt_comparison = GroundTruthComparison(
            sample_id=sample_id or "SAMPLE",
            gt_length_m=gt_len,
            gt_width_m=gt_wid,
            gt_height_m=gt_hei,
            gt_cargo_volume_m3=gt_vol,
            gt_net_weight_tons=gt_net_w,
            gt_gross_weight_tons=gt_gvw,
            length_abs_error_m=len_err,
            volume_abs_error_m3=vol_err,
            volume_ape_percent=vol_ape,
            weight_abs_error_tons=w_err,
            weight_ape_percent=w_ape,
        )

    elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 1)

    full_response = InspectionFullResponse(
        inspection_id=inspection_id,
        timestamp_iso=timestamp_iso,
        sample_id=sample_id,
        plate_number=plate_number,
        depth_source=reconstructed.depth_source,
        annotated_image_base64=seg_result.annotated_image_base64,
        cargo_crop_base64=seg_result.cargo_crop_base64,
        dimensions=metrology.dimensions,
        cargo_volume=metrology.cargo_volume,
        material=validation.material,
        weight=validation.weight,
        compliance=validation.compliance,
        point_cloud_preview=metrology.point_cloud_preview,
        dem_heatmap=metrology.dem_heatmap,
        erp_grn_receipt=validation.erp_grn_receipt,
        ground_truth=gt_comparison,
        processing_time_ms=elapsed_ms,
    )

    save_inspection_record(full_response)
    return full_response


@router.post("/inspect", response_model=InspectionFullResponse)
async def inspect_truck_gate_upload(
    side_image: Optional[UploadFile] = File(default=None),
    top_cargo_image: Optional[UploadFile] = File(default=None),
    point_cloud_file: Optional[UploadFile] = File(default=None),
    sample_id: Optional[str] = Form(default=None),
    plate_number: Optional[str] = Form(default=None),
    axle_override: Optional[int] = Form(default=None),
    bed_floor_height: Optional[float] = Form(default=None),
    force_monocular_depth: bool = Form(default=False),
) -> InspectionFullResponse:
    """
    Inspect an inbound truck via uploaded images/LiDAR files OR a selected benchmark `sample_id`.
    Automatically falls back to Monocular 2D-to-3D Depth Reconstruction when no 3D point cloud
    file is provided (or when `force_monocular_depth=True`).
    """
    samples_map = load_benchmark_samples_map()
    sample_meta: Optional[Dict[str, str]] = None

    side_bytes: Optional[bytes] = None
    cargo_bytes: Optional[bytes] = None
    pc_bytes: Optional[bytes] = None
    pc_filename: Optional[str] = None

    if side_image is not None:
        side_bytes = await side_image.read()
    if top_cargo_image is not None:
        cargo_bytes = await top_cargo_image.read()
    if point_cloud_file is not None and not force_monocular_depth:
        pc_bytes = await point_cloud_file.read()
        pc_filename = point_cloud_file.filename or "uploaded_cloud.bin"

    if sample_id and sample_id in samples_map:
        sample_meta = samples_map[sample_id]
        if side_bytes is None:
            img_rel = sample_meta.get("image_path", "")
            img_full = PROJECT_ROOT / img_rel
            if img_full.exists():
                side_bytes = img_full.read_bytes()
        if cargo_bytes is None:
            cargo_rel = sample_meta.get("cargo_image_path", "")
            cargo_full = PROJECT_ROOT / cargo_rel
            if cargo_rel and cargo_full.exists():
                cargo_bytes = cargo_full.read_bytes()
        if pc_bytes is None and not force_monocular_depth:
            lidar_rel = sample_meta.get("lidar_path", "")
            lidar_full = PROJECT_ROOT / lidar_rel
            if lidar_rel and lidar_full.exists():
                pc_bytes = lidar_full.read_bytes()
                pc_filename = lidar_full.name

    if side_bytes is None:
        raise HTTPException(
            status_code=400,
            detail="Please upload a `side_image` (.jpg/.png) or select a valid `sample_id`.",
        )

    effective_plate = (
        plate_number.strip()
        if plate_number and plate_number.strip()
        else (sample_meta.get("plate_number", "29H-482.19") if sample_meta else "29H-482.19")
    )
    effective_axle = (
        axle_override
        if axle_override in (2, 3, 4, 5)
        else (int(sample_meta["axle_count"]) if sample_meta and "axle_count" in sample_meta else None)
    )
    effective_floor = (
        bed_floor_height
        if bed_floor_height is not None
        else (
            float(sample_meta["bed_floor_height_m"])
            if sample_meta and "bed_floor_height_m" in sample_meta
            else None
        )
    )
    material_hint = sample_meta.get("material_type") if sample_meta else None

    return execute_inspection_pipeline(
        side_image_bytes=side_bytes,
        top_cargo_image_bytes=cargo_bytes,
        point_cloud_bytes=pc_bytes,
        point_cloud_filename=pc_filename,
        plate_number=effective_plate,
        axle_override=effective_axle,
        bed_floor_height=effective_floor,
        material_hint=material_hint,
        sample_meta=sample_meta,
    )


@router.get("/samples", response_model=List[SampleTruckItem])
def get_benchmark_samples() -> List[SampleTruckItem]:
    """List preloaded sample trucks from the KITTI / Cargo benchmark dataset."""
    samples_map = load_benchmark_samples_map()
    response_items: List[SampleTruckItem] = []

    for sid, row in samples_map.items():
        axle_count = int(row.get("axle_count", 3))
        mat_id = row.get("material_type", "dry_yellow_sand")
        mat_spec = MATERIAL_REFERENCE_STORE.get(
            mat_id,
            MATERIAL_REFERENCE_STORE["dry_yellow_sand"],
        )
        img_rel = row.get("image_path", "")
        cargo_rel = row.get("cargo_image_path", "")
        lidar_rel = row.get("lidar_path", "")

        response_items.append(
            SampleTruckItem(
                sample_id=sid,
                title=row.get("title", f"Sample Truck {sid}"),
                plate_number=row.get("plate_number", "29H-000.00"),
                axle_count=axle_count,
                axle_type=f"{axle_count}-axle",
                material_type=mat_id,
                material_display_name=mat_spec.display_name,
                image_url=f"/static/samples/{Path(img_rel).name}" if img_rel else "",
                cargo_image_url=f"/static/samples/{Path(cargo_rel).name}" if cargo_rel else "",
                has_lidar_bin=bool(lidar_rel and (PROJECT_ROOT / lidar_rel).exists()),
                gt_length_m=float(row.get("gt_length_m", 8.8)),
                gt_width_m=float(row.get("gt_width_m", 2.5)),
                gt_height_m=float(row.get("gt_height_m", 3.3)),
                gt_cargo_volume_m3=float(row.get("gt_cargo_volume_m3", 7.5)),
                gt_net_weight_tons=float(row.get("gt_net_weight_tons", 11.5)),
                gt_gross_weight_tons=float(row.get("gt_gross_weight_tons", 22.7)),
                bed_floor_height_m=float(row.get("bed_floor_height_m", 1.35)),
                expected_status=row.get("expected_status", "PASS_AUTO_GRN"),
            )
        )
    return response_items


@router.post("/benchmark/run-all", response_model=HistoryListResponse)
def run_all_benchmark_samples(
    force_monocular_depth: bool = Query(default=False),
) -> HistoryListResponse:
    """
    Execute the inspection pipeline across all benchmark samples to populate
    the Weighbridge/ERP Gate Log and compute MAE, RMSE, MAPE, and ODCR metrics.
    """
    samples_map = load_benchmark_samples_map()
    for _, sample_meta in samples_map.items():
        img_full = PROJECT_ROOT / sample_meta.get("image_path", "")
        if not img_full.exists():
            continue
        side_bytes = img_full.read_bytes()

        cargo_rel = sample_meta.get("cargo_image_path", "")
        cargo_full = PROJECT_ROOT / cargo_rel
        cargo_bytes = cargo_full.read_bytes() if cargo_rel and cargo_full.exists() else None

        lidar_rel = sample_meta.get("lidar_path", "")
        lidar_full = PROJECT_ROOT / lidar_rel
        pc_bytes = (
            lidar_full.read_bytes()
            if (not force_monocular_depth and lidar_rel and lidar_full.exists())
            else None
        )
        pc_name = lidar_full.name if pc_bytes is not None else None

        execute_inspection_pipeline(
            side_image_bytes=side_bytes,
            top_cargo_image_bytes=cargo_bytes,
            point_cloud_bytes=pc_bytes,
            point_cloud_filename=pc_name,
            plate_number=sample_meta.get("plate_number", "29H-482.19"),
            axle_override=int(sample_meta.get("axle_count", 3)),
            bed_floor_height=float(sample_meta.get("bed_floor_height_m", 1.35)),
            material_hint=sample_meta.get("material_type"),
            sample_meta=sample_meta,
        )

    return fetch_history_with_metrics(limit=100)


@router.get("/history", response_model=HistoryListResponse)
def get_inspection_history(limit: int = Query(default=100, ge=1, le=500)) -> HistoryListResponse:
    """Return recent gate inspection logs and summary evaluation metrics (MAE, RMSE, MAPE, ODCR)."""
    return fetch_history_with_metrics(limit=limit)


@router.get("/history/export-csv")
def export_history_evaluation_csv() -> StreamingResponse:
    """Export gate inspection logs and thesis evaluation metrics (MAE, RMSE, MAPE, ODCR) to CSV."""
    history_data = fetch_history_with_metrics(limit=500)
    output = io.StringIO()
    writer = csv.writer(output)

    writer.writerow(
        [
            "Inspection_ID",
            "Timestamp_UTC",
            "Sample_ID",
            "Plate_Number",
            "Axle_Type",
            "Depth_Source",
            "Length_m",
            "Width_m",
            "Height_m",
            "Est_Net_Volume_m3",
            "GT_Volume_m3",
            "Volume_Error_m3",
            "Classified_Material",
            "Effective_Density_t_m3",
            "Est_Net_Weight_Tons",
            "Est_Gross_Weight_Tons",
            "GT_Gross_Weight_Tons",
            "Weight_Error_Tons",
            "Legal_GVW_Limit_Tons",
            "Confidence_Score",
            "Compliance_Status",
        ]
    )

    for row in history_data.items:
        writer.writerow(
            [
                row.inspection_id,
                row.timestamp_iso,
                row.sample_id or "CUSTOM_UPLOAD",
                row.plate_number,
                row.axle_type,
                row.depth_source,
                row.length_m,
                row.width_m,
                row.height_m,
                row.net_volume_m3,
                row.gt_volume_m3 if row.gt_volume_m3 is not None else "",
                row.volume_error_m3 if row.volume_error_m3 is not None else "",
                row.material_name,
                row.bulk_density_t_m3,
                row.net_weight_tons,
                row.gross_weight_tons,
                row.gt_gross_weight_tons if row.gt_gross_weight_tons is not None else "",
                row.weight_error_tons if row.weight_error_tons is not None else "",
                row.legal_gvw_tons,
                row.confidence_score,
                row.compliance_status,
            ]
        )

    writer.writerow([])
    writer.writerow(["--- THESIS CHAPTER 4 BENCHMARK EVALUATION SUMMARY ---"])
    s = history_data.summary
    writer.writerow(["Total_Inspections", s.total_inspections])
    writer.writerow(["Evaluated_With_Ground_Truth", s.evaluated_with_gt_count])
    writer.writerow(["Volume_MAE_m3", s.volume_mae_m3])
    writer.writerow(["Volume_RMSE_m3", s.volume_rmse_m3])
    writer.writerow(["Volume_MAPE_Percent", s.volume_mape_percent])
    writer.writerow(["Weight_MAE_Tons", s.weight_mae_tons])
    writer.writerow(["Weight_RMSE_Tons", s.weight_rmse_tons])
    writer.writerow(["Weight_MAPE_Percent", s.weight_mape_percent])
    writer.writerow(["Dimension_Length_MAE_m", s.dimension_length_mae_m])
    writer.writerow(["Overload_Detection_Compliance_Rate_ODCR_Percent", s.overload_detection_compliance_rate_percent])

    output.seek(0)
    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": "attachment; filename=gate_inspection_thesis_benchmark.csv"
        },
    )


@router.get("/video-samples", response_model=List[VideoSampleItem])
def get_video_samples() -> List[VideoSampleItem]:
    """List preloaded REAL factory gate / haul road dump truck videos ready for 1-click testing."""
    items: List[VideoSampleItem] = []
    for vid_id, spec in PRELOADED_VIDEO_SPECS.items():
        fname = str(spec["filename"])
        vpath = VIDEO_SAMPLES_DIR / fname
        if not vpath.exists():
            continue
        cap = cv2.VideoCapture(str(vpath))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
        fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 360)
        cap.release()

        thumb_name = vpath.with_suffix(".jpg").name
        mat_id = str(spec["material_type"])
        mat_spec = MATERIAL_REFERENCE_STORE.get(mat_id, MATERIAL_REFERENCE_STORE["crushed_stone"])
        axles = int(spec["axle_count"])  # type: ignore

        items.append(
            VideoSampleItem(
                sample_id=vid_id,
                title=str(spec["title"]),
                plate_number=str(spec["plate_number"]),
                axle_count=axles,
                axle_type=f"{axles}-axle",
                material_type=mat_id,
                material_display_name=mat_spec.display_name,
                video_url=f"/static/videos/{fname}",
                thumbnail_url=f"/static/videos/{thumb_name}",
                duration_sec=round(frames / max(fps, 1.0), 1),
                fps=round(fps, 1),
                frame_width=fw,
                frame_height=fh,
                description=str(spec["description"]),
            )
        )
    return items


@router.post("/inspect-video", response_model=InspectionFullResponse)
async def inspect_truck_gate_video(
    video_file: Optional[UploadFile] = File(default=None),
    top_cargo_image: Optional[UploadFile] = File(default=None),
    video_sample_id: Optional[str] = Form(default=None),
    plate_number: Optional[str] = Form(default=None),
    axle_override: Optional[int] = Form(default=None),
    bed_floor_height: Optional[float] = Form(default=None),
    material_override: Optional[str] = Form(default=None),
) -> InspectionFullResponse:
    """
    Primary Video Gate Inspection Endpoint:
    Accepts an uploaded gate camera video (.mp4/.webm/.avi/.mov) OR a preloaded `video_sample_id`.
    Runs temporal background subtraction, truck crossing tracking, multi-frame 3D DEM volume
    stabilization, material classification, mass (tons/kg) & gravitational weight (kN) measurement,
    3-rule safety compliance, and annotated WebM video generation.
    """
    cargo_bytes: Optional[bytes] = None
    if top_cargo_image is not None:
        cargo_bytes = await top_cargo_image.read()

    if video_file is not None:
        raw_bytes = await video_file.read()
        orig_name = video_file.filename or "gate_upload.mp4"
        ext = Path(orig_name).suffix.lower() or ".mp4"
        UPLOADED_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
        saved_name = f"upload_{uuid.uuid4().hex[:8]}{ext}"
        saved_path = UPLOADED_VIDEOS_DIR / saved_name
        saved_path.write_bytes(raw_bytes)

        eff_plate = plate_number.strip() if plate_number and plate_number.strip() else "29H-VID-01"
        mat_hint = material_override if material_override and material_override != "auto" else None

        return inspect_truck_video_stream(
            video_path=saved_path,
            video_filename=orig_name,
            source_video_url=f"/static/uploaded_videos/{saved_name}",
            top_cargo_image_bytes=cargo_bytes,
            plate_number=eff_plate,
            axle_override=axle_override if axle_override in (2, 3, 4, 5) else None,
            bed_floor_height=bed_floor_height,
            material_hint=mat_hint,
            sample_id=None,
        )

    if video_sample_id and video_sample_id in PRELOADED_VIDEO_SPECS:
        spec = PRELOADED_VIDEO_SPECS[video_sample_id]
        fname = str(spec["filename"])
        vpath = VIDEO_SAMPLES_DIR / fname
        if not vpath.exists():
            raise HTTPException(status_code=404, detail=f"Video sample file not found: {fname}")

        if cargo_bytes is None:
            ref_cargo = PROJECT_ROOT / str(spec["cargo_ref_img"])
            if ref_cargo.exists():
                cargo_bytes = ref_cargo.read_bytes()

        eff_plate = (
            plate_number.strip()
            if plate_number and plate_number.strip()
            else str(spec["plate_number"])
        )
        eff_axle = (
            axle_override
            if axle_override in (2, 3, 4, 5)
            else int(spec["axle_count"])  # type: ignore
        )
        mat_hint = (
            material_override
            if material_override and material_override != "auto"
            else str(spec["material_type"])
        )

        return inspect_truck_video_stream(
            video_path=vpath,
            video_filename=fname,
            source_video_url=f"/static/videos/{fname}",
            top_cargo_image_bytes=cargo_bytes,
            plate_number=eff_plate,
            axle_override=eff_axle,
            bed_floor_height=bed_floor_height,
            material_hint=mat_hint,
            sample_id=video_sample_id,
        )

    raise HTTPException(
        status_code=400,
        detail="Please upload a gate `video_file` (.mp4/.webm/.avi/.mov) or choose a `video_sample_id`.",
    )


@router.get("/reference-stores")
def get_reference_stores() -> Dict[str, object]:
    """Return C_mat (Material Bulk Density Store) and C_veh (Vehicle Axle & Tare Store)."""
    return {
        "materials": [m.__dict__ for m in list_all_materials()],
        "vehicles": [v.__dict__ for v in list_all_vehicle_specs()],
    }
