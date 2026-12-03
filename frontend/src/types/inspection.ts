export interface VehicleDimensions {
    length_m: number;
    width_m: number;
    height_m: number;
    max_legal_length_m: number;
    max_legal_width_m: number;
    max_legal_height_m: number;
    bed_length_m: number;
    bed_width_m: number;
    bed_floor_height_m: number;
}

export interface CargoVolume {
    net_volume_m3: number;
    grid_resolution_m: number;
    mean_cargo_depth_m: number;
    peak_cargo_height_m: number;
    occupied_cells: number;
    interpolated_cells: number;
    interpolation_ratio: number;
}

export interface MaterialClassificationItem {
    material_id: string;
    display_name: string;
    probability: number;
    bulk_density_t_m3: number;
    compaction_factor: number;
}

export interface MaterialAnalysis {
    material_id: string;
    display_name: string;
    erp_material_code: string;
    color_hex: string;
    top_probability: number;
    nominal_bulk_density_t_m3: number;
    probability_weighted_density_t_m3: number;
    compaction_factor: number;
    effective_density_t_m3: number;
    class_probabilities: MaterialClassificationItem[];
}

export interface PayloadWeight {
    axle_type: string;
    axle_count: number;
    tare_weight_tons: number;
    net_payload_tons: number;
    net_payload_kg: number;
    gross_vehicle_weight_tons: number;
    gross_vehicle_weight_kg: number;
    net_weight_force_kn: number;
    gross_weight_force_kn: number;
    mean_axle_load_tons: number;
    mean_axle_load_kn: number;
    legal_gvw_limit_tons: number;
    overload_tons: number;
    overload_percentage: number;
}

export interface ComplianceRuleCheck {
    rule_id: string;
    rule_name: string;
    passed: boolean;
    measured_value: string;
    threshold_value: string;
    severity: string;
    detail: string;
}

export interface ComplianceValidation {
    status: "PASS_AUTO_GRN" | "FLAGGED_HOLD";
    gate_action: string;
    composite_confidence_score: number;
    mask_confidence: number;
    dem_completeness_score: number;
    material_confidence: number;
    rules: ComplianceRuleCheck[];
}

export interface Point3DItem {
    x: number;
    y: number;
    z: number;
    region: "ground" | "cabin" | "bed_wall" | "cargo";
    elevation_norm: number;
}

export interface DemHeatmapData {
    grid_z: number[][];
    x_coords: number[];
    y_coords: number[];
    bed_floor_z: number;
    min_z: number;
    max_z: number;
}

export interface VideoTrackedFrameItem {
    frame_index: number;
    timestamp_sec: number;
    thumbnail_base64: string;
    truck_bbox_px: number[];
    est_volume_m3: number;
    est_net_mass_tons: number;
    est_gross_mass_tons: number;
    est_gross_weight_kn: number;
    gate_zone_score: number;
    is_best_keyframe: boolean;
}

export interface VideoInspectionTelemetry {
    video_filename: string;
    source_video_url: string | null;
    annotated_video_url: string | null;
    fps: number;
    total_frames: number;
    duration_sec: number;
    frame_width: number;
    frame_height: number;
    frames_analyzed: number;
    best_frame_index: number;
    best_timestamp_sec: number;
    estimated_speed_kmh: number;
    volume_std_m3: number;
    mass_std_tons: number;
    tracked_frames: VideoTrackedFrameItem[];
}

export interface ErpGrnPayload {
    document_type: string;
    grn_number: string;
    timestamp_iso: string;
    gate_id: string;
    plate_number: string;
    inspection_status: string;
    movement_type: string;
    material_code: string;
    material_description: string;
    net_volume_m3: number;
    effective_density_t_m3: number;
    net_weight_tons: number;
    net_weight_kg: number;
    net_weight_force_kn: number;
    tare_weight_tons: number;
    gross_weight_tons: number;
    gross_weight_force_kn: number;
    mean_axle_load_tons: number;
    legal_gvw_limit_tons: number;
    vehicle_dimensions_m: Record<string, number>;
    axle_configuration: string;
    confidence_score: number;
    auto_post_eligible: boolean;
    hold_reasons: string[];
}

export interface GroundTruthComparison {
    sample_id: string;
    gt_length_m: number;
    gt_width_m: number;
    gt_height_m: number;
    gt_cargo_volume_m3: number;
    gt_net_weight_tons: number;
    gt_gross_weight_tons: number;
    length_abs_error_m: number;
    volume_abs_error_m3: number;
    volume_ape_percent: number;
    weight_abs_error_tons: number;
    weight_ape_percent: number;
}

export interface InspectionFullResponse {
    inspection_id: string;
    timestamp_iso: string;
    sample_id: string | null;
    plate_number: string;
    input_mode: "video" | "image";
    depth_source: string;
    annotated_image_base64: string;
    cargo_crop_base64: string;
    dimensions: VehicleDimensions;
    cargo_volume: CargoVolume;
    material: MaterialAnalysis;
    weight: PayloadWeight;
    compliance: ComplianceValidation;
    point_cloud_preview: Point3DItem[];
    dem_heatmap: DemHeatmapData;
    erp_grn_receipt: ErpGrnPayload;
    ground_truth: GroundTruthComparison | null;
    video_telemetry: VideoInspectionTelemetry | null;
    processing_time_ms: number;
}

export interface SampleTruckItem {
    sample_id: string;
    title: string;
    plate_number: string;
    axle_count: number;
    axle_type: string;
    material_type: string;
    material_display_name: string;
    image_url: string;
    cargo_image_url: string;
    has_lidar_bin: boolean;
    gt_length_m: number;
    gt_width_m: number;
    gt_height_m: number;
    gt_cargo_volume_m3: number;
    gt_net_weight_tons: number;
    gt_gross_weight_tons: number;
    bed_floor_height_m: number;
    expected_status: "PASS_AUTO_GRN" | "FLAGGED_HOLD";
}

export interface VideoSampleItem {
    sample_id: string;
    title: string;
    plate_number: string;
    axle_count: number;
    axle_type: string;
    material_type: string;
    material_display_name: string;
    video_url: string;
    thumbnail_url: string;
    duration_sec: number;
    fps: number;
    frame_width: number;
    frame_height: number;
    description: string;
}

export interface InspectionHistoryRow {
    inspection_id: string;
    timestamp_iso: string;
    sample_id: string | null;
    plate_number: string;
    axle_type: string;
    length_m: number;
    width_m: number;
    height_m: number;
    net_volume_m3: number;
    material_name: string;
    bulk_density_t_m3: number;
    net_weight_tons: number;
    gross_weight_tons: number;
    legal_gvw_tons: number;
    confidence_score: number;
    compliance_status: "PASS_AUTO_GRN" | "FLAGGED_HOLD";
    depth_source: string;
    gt_volume_m3: number | null;
    gt_gross_weight_tons: number | null;
    volume_error_m3: number | null;
    weight_error_tons: number | null;
}

export interface BenchmarkMetricsSummary {
    total_inspections: number;
    evaluated_with_gt_count: number;
    pass_count: number;
    hold_count: number;
    volume_mae_m3: number;
    volume_rmse_m3: number;
    volume_mape_percent: number;
    weight_mae_tons: number;
    weight_rmse_tons: number;
    weight_mape_percent: number;
    dimension_length_mae_m: number;
    overload_detection_compliance_rate_percent: number;
}

export interface HistoryListResponse {
    summary: BenchmarkMetricsSummary;
    items: InspectionHistoryRow[];
}

export interface MaterialReferenceSpec {
    material_id: string;
    display_name: string;
    bulk_density_t_m3: number;
    compaction_factor: number;
    color_hex: string;
    erp_material_code: string;
}

export interface VehicleReferenceSpec {
    axle_type: string;
    axle_count: number;
    tare_weight_tons: number;
    legal_gvw_tons: number;
    max_length_m: number;
    max_width_m: number;
    max_height_m: number;
    default_bed_floor_height_m: number;
    standard_bed_wall_height_m: number;
}

export interface ReferenceStoresResponse {
    materials: MaterialReferenceSpec[];
    vehicles: VehicleReferenceSpec[];
}
