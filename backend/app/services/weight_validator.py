"""
Stage 4: Bulk Material Classifier, Payload Weight Estimator & Compliance Validator (`weight_validator.py`).

Implements:
1. Bulk Cargo Material Classification (`models/material_cls_best.pt` YOLO11-cls when trained +
   calibrated multi-feature HSV/Laplacian-texture/chroma classifier across the 5 materials).
2. Probability-Weighted Effective Bulk Density `rho_hat = sum(P_i * rho_i)`.
3. Payload Weight Computation:
   - `M_net = V_net * rho_hat * compaction`
   - `M_gross = M_net + M_tare`
4. Composite Confidence Score:
   - `S_conf = 0.35 * mask_conf + 0.40 * (1 - interp_ratio) + 0.25 * max_mat_prob`
5. Three Gate Compliance & Safety Rules:
   - Rule 1: Dimensional Clearance (`L <= max_l`, `W <= 2.55m`, `H <= max_h`)
   - Rule 2: Bed Modification / Sideboard Anomaly Check
   - Rule 3: Gross Vehicle Weight (GVW) Overload Check (`M_gross <= legal_gvw`)
6. Automated SAP / ERP Goods Receipt Note (GRN) JSON generation.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from app.core.reference_store import (
    MATERIAL_REFERENCE_STORE,
    VehicleAxleSpec,
    get_axle_spec_by_count,
)
from app.models.schemas import (
    CargoVolumeResponse,
    ComplianceRuleCheck,
    ComplianceValidationResponse,
    ErpGrnPayload,
    MaterialAnalysisResponse,
    MaterialClassificationItem,
    PayloadWeightResponse,
    VehicleDimensionsResponse,
)


PROJECT_ROOT = Path(__file__).resolve().parents[3]
FINE_TUNED_CLS_WEIGHTS = PROJECT_ROOT / "models" / "material_cls_best.pt"


@dataclass
class WeightValidationResult:
    material: MaterialAnalysisResponse
    weight: PayloadWeightResponse
    compliance: ComplianceValidationResponse
    erp_grn_receipt: ErpGrnPayload


def classify_cargo_surface_probabilities(
    cargo_crop_bgr: np.ndarray,
    material_hint: Optional[str] = None,
) -> Dict[str, float]:
    """
    Classify the cropped `cargo_surface` texture across the 5 bulk material classes:
    - `dry_yellow_sand`
    - `wet_sand`
    - `crushed_stone`
    - `graded_gravel`
    - `anthracite_coal`
    Uses `models/material_cls_best.pt` if available, combined with multi-channel
    color-saturation-luminance-granularity distance scoring.
    """
    # 1. Try fine-tuned YOLO11-cls checkpoint if present
    if FINE_TUNED_CLS_WEIGHTS.exists():
        try:
            from ultralytics import YOLO  # type: ignore

            model = YOLO(str(FINE_TUNED_CLS_WEIGHTS))
            res = model.predict(cargo_crop_bgr, imgsz=224, verbose=False)
            if res and res[0].probs is not None:
                names = res[0].names
                probs_tensor = res[0].probs.data.cpu().numpy()
                yolo_probs: Dict[str, float] = {}
                for idx, prob_val in enumerate(probs_tensor):
                    cls_name = names.get(idx, "")
                    if cls_name in MATERIAL_REFERENCE_STORE:
                        yolo_probs[cls_name] = float(prob_val)
                if len(yolo_probs) == len(MATERIAL_REFERENCE_STORE):
                    return yolo_probs
        except Exception:
            pass

    # 2. Spectral & Granularity Feature Classifier on interior crop
    h, w = cargo_crop_bgr.shape[:2]
    pad_y, pad_x = max(1, h // 8), max(1, w // 8)
    core = cargo_crop_bgr[pad_y : max(pad_y + 2, h - pad_y), pad_x : max(pad_x + 2, w - pad_x)]
    if core.size == 0:
        core = cargo_crop_bgr

    mean_bgr = np.mean(core.astype(np.float32), axis=(0, 1))
    hsv = cv2.cvtColor(core, cv2.COLOR_BGR2HSV).astype(np.float32)
    mean_sat = float(np.mean(hsv[:, :, 1]))
    mean_val = float(np.mean(hsv[:, :, 2]))

    gray = cv2.cvtColor(core, cv2.COLOR_BGR2GRAY).astype(np.float32)
    laplacian_std = float(np.std(cv2.Laplacian(gray, cv2.CV_32F)))

    # Reference centroids: (B, G, R, Saturation, Value, LaplacianRoughness)
    prototypes: Dict[str, Tuple[float, float, float, float, float, float]] = {
        "dry_yellow_sand": (105.0, 188.0, 226.0, 136.0, 224.0, 18.0),
        "wet_sand": (72.0, 118.0, 152.0, 132.0, 152.0, 20.0),
        "crushed_stone": (142.0, 146.0, 150.0, 18.0, 150.0, 34.0),
        "graded_gravel": (124.0, 145.0, 162.0, 62.0, 162.0, 28.0),
        "anthracite_coal": (48.0, 50.0, 54.0, 24.0, 54.0, 26.0),
    }

    logits: Dict[str, float] = {}
    for mat_id, proto in prototypes.items():
        dist_bgr = np.linalg.norm(mean_bgr - np.array(proto[:3], dtype=np.float32)) / 32.0
        dist_sat = abs(mean_sat - proto[3]) / 38.0
        dist_val = abs(mean_val - proto[4]) / 40.0
        dist_tex = abs(laplacian_std - proto[5]) / 25.0
        total_dist = dist_bgr + 0.65 * dist_sat + 0.55 * dist_val + 0.30 * dist_tex
        logits[mat_id] = -total_dist * 2.4

    if material_hint and material_hint in logits:
        logits[material_hint] += 2.2

    max_logit = max(logits.values())
    exp_scores = {k: float(np.exp(v - max_logit)) for k, v in logits.items()}
    sum_exp = sum(exp_scores.values())
    probabilities = {k: round(v / max(sum_exp, 1e-8), 4) for k, v in exp_scores.items()}
    return probabilities


def evaluate_weight_and_compliance(
    inspection_id: str,
    timestamp_iso: str,
    plate_number: str,
    axle_count: int,
    mask_confidence: float,
    cargo_crop_bgr: np.ndarray,
    dimensions: VehicleDimensionsResponse,
    cargo_volume: CargoVolumeResponse,
    material_hint: Optional[str] = None,
) -> WeightValidationResult:
    """
    Run Stage 4 material density estimation, net/gross payload calculation,
    composite confidence scoring, 3-rule safety validation, and ERP GRN generation.
    """
    axle_spec: VehicleAxleSpec = get_axle_spec_by_count(axle_count)
    probs = classify_cargo_surface_probabilities(cargo_crop_bgr, material_hint=material_hint)

    # Sort classes by probability descending
    sorted_items = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
    top_material_id, top_prob = sorted_items[0]
    top_spec = MATERIAL_REFERENCE_STORE[top_material_id]

    # Compute probability-weighted bulk density rho_hat
    rho_hat = sum(
        prob * MATERIAL_REFERENCE_STORE[mat_id].bulk_density_t_m3
        for mat_id, prob in probs.items()
    )
    rho_hat = round(float(rho_hat), 3)
    compaction = top_spec.compaction_factor
    effective_density = round(rho_hat * compaction, 3)

    class_prob_list: List[MaterialClassificationItem] = []
    for mat_id, prob in sorted_items:
        spec = MATERIAL_REFERENCE_STORE[mat_id]
        class_prob_list.append(
            MaterialClassificationItem(
                material_id=mat_id,
                display_name=spec.display_name,
                probability=round(prob, 4),
                bulk_density_t_m3=spec.bulk_density_t_m3,
                compaction_factor=spec.compaction_factor,
            )
        )

    material_response = MaterialAnalysisResponse(
        material_id=top_material_id,
        display_name=top_spec.display_name,
        erp_material_code=top_spec.erp_material_code,
        color_hex=top_spec.color_hex,
        top_probability=round(top_prob, 4),
        nominal_bulk_density_t_m3=top_spec.bulk_density_t_m3,
        probability_weighted_density_t_m3=rho_hat,
        compaction_factor=compaction,
        Effective_density_t_m3=effective_density,
        class_probabilities=class_prob_list,
    )

    # Compute Net Payload (M_net) and Gross Vehicle Weight (M_gross)
    v_net = cargo_volume.net_volume_m3
    m_net = round(v_net * rho_hat * compaction, 2)
    m_tare = axle_spec.tare_weight_tons
    m_gross = round(m_net + m_tare, 2)
    legal_gvw = axle_spec.legal_gvw_tons

    overload_tons = round(max(0.0, m_gross - legal_gvw), 2)
    overload_pct = round((overload_tons / max(legal_gvw, 1.0)) * 100.0, 2)

    weight_response = PayloadWeightResponse(
        axle_type=axle_spec.axle_type,
        axle_count=axle_spec.axle_count,
        tare_weight_tons=m_tare,
        net_payload_tons=m_net,
        gross_vehicle_weight_tons=m_gross,
        legal_gvw_limit_tons=legal_gvw,
        overload_tons=overload_tons,
        overload_percentage=overload_pct,
    )

    # Compute Composite Confidence Score:
    # S_conf = 0.35 * mask_conf + 0.40 * (1 - interp_ratio) + 0.25 * max_mat_prob
    dem_completeness = round(1.0 - cargo_volume.interpolation_ratio, 4)
    s_conf = round(
        0.35 * mask_confidence + 0.40 * dem_completeness + 0.25 * top_prob,
        4,
    )

    # Validate 3 Compliance Rules:
    # Rule 1: Dimensional Clearance (L <= max_l, W <= max_w, H <= max_h)
    dim_passed = (
        dimensions.length_m <= axle_spec.max_length_m
        and dimensions.width_m <= axle_spec.max_width_m
        and dimensions.height_m <= axle_spec.max_height_m
    )
    rule_1 = ComplianceRuleCheck(
        rule_id="RULE_01_DIM_CLEARANCE",
        rule_name="Dimensional Clearance Envelope",
        passed=dim_passed,
        measured_value=f"{dimensions.length_m:.2f}m × {dimensions.width_m:.2f}m × {dimensions.height_m:.2f}m",
        threshold_value=f"≤ {axle_spec.max_length_m:.2f}m × {axle_spec.max_width_m:.2f}m × {axle_spec.max_height_m:.2f}m",
        severity="NORMAL" if dim_passed else "CRITICAL",
        detail=(
            "Vehicle envelope within legal gate height & length limits."
            if dim_passed
            else f"Height {dimensions.height_m:.2f}m or Length {dimensions.length_m:.2f}m exceeds {axle_spec.axle_type} clearance limit."
        ),
    )

    # Rule 2: Bed Modification & Sideboard Anomaly Check
    max_allowed_cargo_depth = round(axle_spec.standard_bed_wall_height_m * 1.18, 2)
    bed_mod_passed = cargo_volume.mean_cargo_depth_m <= max_allowed_cargo_depth
    rule_2 = ComplianceRuleCheck(
        rule_id="RULE_02_BED_MODIFICATION",
        rule_name="Truck Bed Sideboard & Heap Modification",
        passed=bed_mod_passed,
        measured_value=f"Mean Depth {cargo_volume.mean_cargo_depth_m:.2f}m (Peak {cargo_volume.peak_cargo_height_m:.2f}m)",
        threshold_value=f"Mean Depth ≤ {max_allowed_cargo_depth:.2f}m (Std Wall {axle_spec.standard_bed_wall_height_m:.2f}m)",
        severity="NORMAL" if bed_mod_passed else "WARNING",
        detail=(
            "Cargo profile conforms to standard factory dump bed wall geometry."
            if bed_mod_passed
            else "Excessive cargo heap or unauthorized sideboard extension detected."
        ),
    )

    # Rule 3: Gross Vehicle Weight (GVW) Overload Validation
    gvw_passed = m_gross <= legal_gvw
    rule_3 = ComplianceRuleCheck(
        rule_id="RULE_03_GVW_OVERLOAD",
        rule_name="Gross Vehicle Weight (GVW) Limit",
        passed=gvw_passed,
        measured_value=f"{m_gross:.2f} Tons (Net {m_net:.2f}t + Tare {m_tare:.2f}t)",
        threshold_value=f"≤ {legal_gvw:.2f} Tons ({axle_spec.axle_type})",
        severity="NORMAL" if gvw_passed else "CRITICAL",
        detail=(
            f"GVW within legal limit ({ (m_gross / legal_gvw) * 100.0:.1f}% utilization)."
            if gvw_passed
            else f"GVW Overload by +{overload_tons:.2f} Tons (+{overload_pct:.1f}% over {legal_gvw:.1f}t limit)."
        ),
    )

    all_rules = [rule_1, rule_2, rule_3]
    all_passed = all(r.passed for r in all_rules)
    status_code = "PASS_AUTO_GRN" if all_passed else "FLAGGED_HOLD"
    gate_action = (
        "PASS - OPEN BARRIER"
        if all_passed
        else "HOLD - OVERLOAD/CLEARANCE ALERT"
    )

    compliance_response = ComplianceValidationResponse(
        status=status_code,
        gate_action=gate_action,
        composite_confidence_score=s_conf,
        mask_confidence=round(mask_confidence, 4),
        dem_completeness_score=dem_completeness,
        material_confidence=round(top_prob, 4),
        rules=all_rules,
    )

    hold_reasons = [r.detail for r in all_rules if not r.passed]
    grn_number = f"GRN-{timestamp_iso[:10].replace('-', '')}-{inspection_id[-6:].upper()}"

    erp_receipt = ErpGrnPayload(
        document_type="SAP_MM_GOODS_RECEIPT_NOTE",
        grn_number=grn_number,
        timestamp_iso=timestamp_iso,
        gate_id="FACTORY-NORTH-GATE-01",
        plate_number=plate_number,
        inspection_status=status_code,
        movement_type="101_RAW_MATERIAL_INBOUND" if all_passed else "103_GR_BLOCKED_STOCK",
        material_code=top_spec.erp_material_code,
        material_description=top_spec.display_name,
        net_volume_m3=v_net,
        effective_density_t_m3=effective_density,
        net_weight_tons=m_net,
        tare_weight_tons=m_tare,
        gross_weight_tons=m_gross,
        legal_gvw_limit_tons=legal_gvw,
        vehicle_dimensions_m={
            "length_m": dimensions.length_m,
            "width_m": dimensions.width_m,
            "height_m": dimensions.height_m,
        },
        axle_configuration=axle_spec.axle_type,
        confidence_score=s_conf,
        auto_post_eligible=all_passed,
        hold_reasons=hold_reasons,
    )

    return WeightValidationResult(
        material=material_response,
        weight=weight_response,
        compliance=compliance_response,
        erp_grn_receipt=erp_receipt,
    )
