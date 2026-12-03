"""
Pydantic v2 Data Models & API Schemas for 3D Gate Truck Inspection System.
Supports both Video Gate Streams (primary input) and Static Image / 3D LiDAR inputs,
reporting Volume (m³), Mass (metric tons & kg), and Gravitational Weight Force (kN).
"""

from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class VehicleDimensionsResponse(BaseModel):
    length_m: float = Field(..., description="Oriented Bounding Box Length (L) in meters")
    width_m: float = Field(..., description="Oriented Bounding Box Width (W) in meters")
    height_m: float = Field(..., description="Oriented Bounding Box Height (H) in meters")
    max_legal_length_m: float
    max_legal_width_m: float
    max_legal_height_m: float
    bed_length_m: float
    bed_width_m: float
    bed_floor_height_m: float


class CargoVolumeResponse(BaseModel):
    net_volume_m3: float = Field(..., description="Net Cargo Volume (V_net) in cubic meters")
    grid_resolution_m: float = Field(default=0.05)
    mean_cargo_depth_m: float
    peak_cargo_height_m: float
    occupied_cells: int
    interpolated_cells: int
    interpolation_ratio: float


class MaterialClassificationItem(BaseModel):
    material_id: str
    display_name: str
    probability: float
    bulk_density_t_m3: float
    compaction_factor: float


class MaterialAnalysisResponse(BaseModel):
    material_id: str
    display_name: str
    erp_material_code: str
    color_hex: str
    top_probability: float
    nominal_bulk_density_t_m3: float
    probability_weighted_density_t_m3: float
    compaction_factor: float
    effective_density_t_m3: float
    class_probabilities: List[MaterialClassificationItem]


class PayloadWeightResponse(BaseModel):
    axle_type: str
    axle_count: int
    tare_weight_tons: float
    net_payload_tons: float = Field(..., description="Net Cargo Mass M_net in metric tons")
    net_payload_kg: float = Field(..., description="Net Cargo Mass M_net in kilograms")
    gross_vehicle_weight_tons: float = Field(..., description="Gross Vehicle Mass M_gross in metric tons")
    gross_vehicle_weight_kg: float = Field(..., description="Gross Vehicle Mass M_gross in kilograms")
    net_weight_force_kn: float = Field(..., description="Net Cargo Gravitational Weight P_net = M_net * 9.81 (kN)")
    gross_weight_force_kn: float = Field(..., description="Gross Vehicle Gravitational Weight P_gross = M_gross * 9.81 (kN)")
    mean_axle_load_tons: float = Field(..., description="Average Mass Load per Axle (tons/axle)")
    mean_axle_load_kn: float = Field(..., description="Average Weight Force per Axle (kN/axle)")
    legal_gvw_limit_tons: float
    overload_tons: float
    overload_percentage: float


class ComplianceRuleCheck(BaseModel):
    rule_id: str
    rule_name: str
    passed: bool
    measured_value: str
    threshold_value: str
    severity: str
    detail: str


class ComplianceValidationResponse(BaseModel):
    status: str = Field(..., description="PASS_AUTO_GRN or FLAGGED_HOLD")
    gate_action: str = Field(..., description="PASS - OPEN BARRIER or HOLD - OVERLOAD/CLEARANCE ALERT")
    composite_confidence_score: float
    mask_confidence: float
    dem_completeness_score: float
    material_confidence: float
    rules: List[ComplianceRuleCheck]


class Point3DItem(BaseModel):
    x: float
    y: float
    z: float
    region: str
    elevation_norm: float


class DemHeatmapData(BaseModel):
    grid_z: List[List[float]]
    x_coords: List[float]
    y_coords: List[float]
    bed_floor_z: float
    min_z: float
    max_z: float


class VideoTrackedFrameItem(BaseModel):
    frame_index: int
    timestamp_sec: float
    thumbnail_base64: str
    truck_bbox_px: List[int]
    est_volume_m3: float
    est_net_mass_tons: float
    est_gross_mass_tons: float
    est_gross_weight_kn: float
    gate_zone_score: float
    is_best_keyframe: bool


class VideoInspectionTelemetry(BaseModel):
    video_filename: str
    source_video_url: Optional[str] = None
    annotated_video_url: Optional[str] = None
    fps: float
    total_frames: int
    duration_sec: float
    frame_width: int
    frame_height: int
    frames_analyzed: int
    best_frame_index: int
    best_timestamp_sec: float
    estimated_speed_kmh: float
    volume_std_m3: float
    mass_std_tons: float
    tracked_frames: List[VideoTrackedFrameItem]


class ErpGrnPayload(BaseModel):
    document_type: str
    grn_number: str
    timestamp_iso: str
    gate_id: str
    plate_number: str
    inspection_status: str
    movement_type: str
    material_code: str
    material_description: str
    net_volume_m3: float
    effective_density_t_m3: float
    net_weight_tons: float
    net_weight_kg: float
    net_weight_force_kn: float
    tare_weight_tons: float
    gross_weight_tons: float
    gross_weight_force_kn: float
    mean_axle_load_tons: float
    legal_gvw_limit_tons: float
    vehicle_dimensions_m: Dict[str, float]
    axle_configuration: str
    confidence_score: float
    auto_post_eligible: bool
    hold_reasons: List[str]


class GroundTruthComparison(BaseModel):
    sample_id: str
    gt_length_m: float
    gt_width_m: float
    gt_height_m: float
    gt_cargo_volume_m3: float
    gt_net_weight_tons: float
    gt_gross_weight_tons: float
    length_abs_error_m: float
    volume_abs_error_m3: float
    volume_ape_percent: float
    weight_abs_error_tons: float
    weight_ape_percent: float


class InspectionFullResponse(BaseModel):
    inspection_id: str
    timestamp_iso: str
    sample_id: Optional[str] = None
    plate_number: str
    input_mode: str = Field(default="image", description="'video' or 'image'")
    depth_source: str
    annotated_image_base64: str
    cargo_crop_base64: str
    dimensions: VehicleDimensionsResponse
    cargo_volume: CargoVolumeResponse
    material: MaterialAnalysisResponse
    weight: PayloadWeightResponse
    compliance: ComplianceValidationResponse
    point_cloud_preview: List[Point3DItem]
    dem_heatmap: DemHeatmapData
    erp_grn_receipt: ErpGrnPayload
    ground_truth: Optional[GroundTruthComparison] = None
    video_telemetry: Optional[VideoInspectionTelemetry] = None
    processing_time_ms: float


class SampleTruckItem(BaseModel):
    sample_id: str
    title: str
    plate_number: str
    axle_count: int
    axle_type: str
    material_type: str
    material_display_name: str
    image_url: str
    cargo_image_url: str
    has_lidar_bin: bool
    gt_length_m: float
    gt_width_m: float
    gt_height_m: float
    gt_cargo_volume_m3: float
    gt_net_weight_tons: float
    gt_gross_weight_tons: float
    bed_floor_height_m: float
    expected_status: str


class VideoSampleItem(BaseModel):
    sample_id: str
    title: str
    plate_number: str
    axle_count: int
    axle_type: str
    material_type: str
    material_display_name: str
    video_url: str
    thumbnail_url: str
    duration_sec: float
    fps: float
    frame_width: int
    frame_height: int
    description: str


class InspectionHistoryRow(BaseModel):
    inspection_id: str
    timestamp_iso: str
    sample_id: Optional[str] = None
    plate_number: str
    axle_type: str
    length_m: float
    width_m: float
    height_m: float
    net_volume_m3: float
    material_name: str
    bulk_density_t_m3: float
    net_weight_tons: float
    gross_weight_tons: float
    legal_gvw_tons: float
    confidence_score: float
    compliance_status: str
    depth_source: str
    gt_volume_m3: Optional[float] = None
    gt_gross_weight_tons: Optional[float] = None
    volume_error_m3: Optional[float] = None
    weight_error_tons: Optional[float] = None


class BenchmarkMetricsSummary(BaseModel):
    total_inspections: int
    evaluated_with_gt_count: int
    pass_count: int
    hold_count: int
    volume_mae_m3: float
    volume_rmse_m3: float
    volume_mape_percent: float
    weight_mae_tons: float
    weight_rmse_tons: float
    weight_mape_percent: float
    dimension_length_mae_m: float
    overload_detection_compliance_rate_percent: float


class HistoryListResponse(BaseModel):
    summary: BenchmarkMetricsSummary
    items: List[InspectionHistoryRow]
