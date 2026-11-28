"""
Reference Stores for Material Bulk Density (C_mat) and Vehicle Axle & Tare Specifications (C_veh).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class MaterialSpec:
    material_id: str
    display_name: str
    bulk_density_t_m3: float
    compaction_factor: float
    color_hex: str
    erp_material_code: str


@dataclass(frozen=True)
class VehicleAxleSpec:
    axle_type: str
    axle_count: int
    tare_weight_tons: float
    legal_gvw_tons: float
    max_length_m: float
    max_width_m: float
    max_height_m: float
    default_bed_floor_height_m: float
    standard_bed_wall_height_m: float


MATERIAL_REFERENCE_STORE: Dict[str, MaterialSpec] = {
    "dry_yellow_sand": MaterialSpec(
        material_id="dry_yellow_sand",
        display_name="Dry Yellow Sand",
        bulk_density_t_m3=1.45,
        compaction_factor=1.04,
        color_hex="#EAB308",
        erp_material_code="MAT-SAND-DRY-01",
    ),
    "wet_sand": MaterialSpec(
        material_id="wet_sand",
        display_name="Wet Sand / Alluvial Soil",
        bulk_density_t_m3=1.85,
        compaction_factor=1.06,
        color_hex="#B45309",
        erp_material_code="MAT-SAND-WET-02",
    ),
    "crushed_stone": MaterialSpec(
        material_id="crushed_stone",
        display_name="Crushed Stone (1x2 Aggregate)",
        bulk_density_t_m3=1.60,
        compaction_factor=1.03,
        color_hex="#64748B",
        erp_material_code="MAT-STN-CRSH-03",
    ),
    "graded_gravel": MaterialSpec(
        material_id="graded_gravel",
        display_name="Graded River Gravel",
        bulk_density_t_m3=1.55,
        compaction_factor=1.03,
        color_hex="#94A3B8",
        erp_material_code="MAT-GRV-GRAD-04",
    ),
    "anthracite_coal": MaterialSpec(
        material_id="anthracite_coal",
        display_name="Anthracite Bulk Coal",
        bulk_density_t_m3=0.85,
        compaction_factor=1.05,
        color_hex="#334155",
        erp_material_code="MAT-COAL-ANT-05",
    ),
}


VEHICLE_AXLE_REFERENCE_STORE: Dict[str, VehicleAxleSpec] = {
    "2-axle": VehicleAxleSpec(
        axle_type="2-axle",
        axle_count=2,
        tare_weight_tons=6.5,
        legal_gvw_tons=16.0,
        max_length_m=8.5,
        max_width_m=2.55,
        max_height_m=3.5,
        default_bed_floor_height_m=1.25,
        standard_bed_wall_height_m=1.10,
    ),
    "3-axle": VehicleAxleSpec(
        axle_type="3-axle",
        axle_count=3,
        tare_weight_tons=11.2,
        legal_gvw_tons=24.0,
        max_length_m=9.5,
        max_width_m=2.55,
        max_height_m=3.7,
        default_bed_floor_height_m=1.35,
        standard_bed_wall_height_m=1.35,
    ),
    "4-axle": VehicleAxleSpec(
        axle_type="4-axle",
        axle_count=4,
        tare_weight_tons=14.5,
        legal_gvw_tons=30.0,
        max_length_m=10.5,
        max_width_m=2.55,
        max_height_m=3.8,
        default_bed_floor_height_m=1.38,
        standard_bed_wall_height_m=1.50,
    ),
    "5-axle": VehicleAxleSpec(
        axle_type="5-axle",
        axle_count=5,
        tare_weight_tons=16.8,
        legal_gvw_tons=44.0,
        max_length_m=15.0,
        max_width_m=2.55,
        max_height_m=4.0,
        default_bed_floor_height_m=1.42,
        standard_bed_wall_height_m=1.65,
    ),
}


def get_axle_spec_by_count(axle_count: int) -> VehicleAxleSpec:
    """Resolve a vehicle specification from axle count (clamped to [2, 5])."""
    clamped = max(2, min(5, axle_count))
    key = f"{clamped}-axle"
    return VEHICLE_AXLE_REFERENCE_STORE[key]


def get_axle_spec_by_key(axle_key: str) -> VehicleAxleSpec:
    """Resolve a vehicle specification from string key like '3-axle' or '3'."""
    normalized = axle_key.strip().lower()
    if normalized in VEHICLE_AXLE_REFERENCE_STORE:
        return VEHICLE_AXLE_REFERENCE_STORE[normalized]
    digits = "".join(ch for ch in normalized if ch.isdigit())
    if digits:
        return get_axle_spec_by_count(int(digits))
    return VEHICLE_AXLE_REFERENCE_STORE["3-axle"]


def list_all_materials() -> List[MaterialSpec]:
    return list(MATERIAL_REFERENCE_STORE.values())


def list_all_vehicle_specs() -> List[VehicleAxleSpec]:
    return list(VEHICLE_AXLE_REFERENCE_STORE.values())
