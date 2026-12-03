"""
SQLite Persistence Layer for Gate Truck Inspection Logs & Thesis Benchmark Metrics.
Computes MAE, RMSE, MAPE, and ODCR (Overload Detection & Compliance Rate).
"""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path
from typing import List, Optional

from app.models.schemas import (
    BenchmarkMetricsSummary,
    HistoryListResponse,
    InspectionFullResponse,
    InspectionHistoryRow,
)


BACKEND_ROOT = Path(__file__).resolve().parents[2]
DB_DIR = BACKEND_ROOT / "data"
DB_PATH = DB_DIR / "gate_inspections.db"


def get_connection() -> sqlite3.Connection:
    DB_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(DB_PATH))
    connection.row_factory = sqlite3.Row
    return connection


def init_database() -> None:
    """Create the gate_inspections table if it does not exist."""
    with get_connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS gate_inspections (
                inspection_id TEXT PRIMARY KEY,
                timestamp_iso TEXT NOT NULL,
                sample_id TEXT,
                plate_number TEXT NOT NULL,
                axle_type TEXT NOT NULL,
                length_m REAL NOT NULL,
                width_m REAL NOT NULL,
                height_m REAL NOT NULL,
                net_volume_m3 REAL NOT NULL,
                material_name TEXT NOT NULL,
                bulk_density_t_m3 REAL NOT NULL,
                net_weight_tons REAL NOT NULL,
                gross_weight_tons REAL NOT NULL,
                legal_gvw_tons REAL NOT NULL,
                confidence_score REAL NOT NULL,
                compliance_status TEXT NOT NULL,
                depth_source TEXT NOT NULL,
                gt_length_m REAL,
                gt_volume_m3 REAL,
                gt_gross_weight_tons REAL,
                full_payload_json TEXT
            )
            """
        )
        conn.commit()


def save_inspection_record(result: InspectionFullResponse) -> None:
    """Persist a completed inspection into SQLite."""
    init_database()
    gt_len: Optional[float] = result.ground_truth.gt_length_m if result.ground_truth else None
    gt_vol: Optional[float] = result.ground_truth.gt_cargo_volume_m3 if result.ground_truth else None
    gt_gvw: Optional[float] = result.ground_truth.gt_gross_weight_tons if result.ground_truth else None

    with get_connection() as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO gate_inspections (
                inspection_id, timestamp_iso, sample_id, plate_number, axle_type,
                length_m, width_m, height_m, net_volume_m3, material_name,
                bulk_density_t_m3, net_weight_tons, gross_weight_tons, legal_gvw_tons,
                confidence_score, compliance_status, depth_source,
                gt_length_m, gt_volume_m3, gt_gross_weight_tons, full_payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.inspection_id,
                result.timestamp_iso,
                result.sample_id,
                result.plate_number,
                result.weight.axle_type,
                result.dimensions.length_m,
                result.dimensions.width_m,
                result.dimensions.height_m,
                result.cargo_volume.net_volume_m3,
                result.material.display_name,
                result.material.effective_density_t_m3,
                result.weight.net_payload_tons,
                result.weight.gross_vehicle_weight_tons,
                result.weight.legal_gvw_limit_tons,
                result.compliance.composite_confidence_score,
                result.compliance.status,
                result.depth_source,
                gt_len,
                gt_vol,
                gt_gvw,
                json.dumps(result.erp_grn_receipt.model_dump()),
            ),
        )
        conn.commit()


def fetch_history_with_metrics(limit: int = 100) -> HistoryListResponse:
    """Return recent inspection logs together with MAE, RMSE, MAPE, and ODCR metrics."""
    init_database()
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT * FROM gate_inspections
            ORDER BY timestamp_iso DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    items: List[InspectionHistoryRow] = []
    vol_abs_errors: List[float] = []
    vol_sq_errors: List[float] = []
    vol_ape_list: List[float] = []

    weight_abs_errors: List[float] = []
    weight_sq_errors: List[float] = []
    weight_ape_list: List[float] = []

    len_abs_errors: List[float] = []
    correct_compliance_decisions = 0
    evaluated_gt_count = 0
    pass_count = 0
    hold_count = 0

    for row in rows:
        status = str(row["compliance_status"])
        if status == "PASS_AUTO_GRN":
            pass_count += 1
        else:
            hold_count += 1

        gt_vol = row["gt_volume_m3"]
        gt_gvw = row["gt_gross_weight_tons"]
        gt_len = row["gt_length_m"]

        est_vol = float(row["net_volume_m3"])
        est_gvw = float(row["gross_weight_tons"])
        est_len = float(row["length_m"])
        legal_gvw = float(row["legal_gvw_tons"])

        vol_err: Optional[float] = None
        weight_err: Optional[float] = None

        if gt_vol is not None and gt_gvw is not None:
            evaluated_gt_count += 1
            gt_vol_f = float(gt_vol)
            gt_gvw_f = float(gt_gvw)

            vol_err = round(est_vol - gt_vol_f, 3)
            weight_err = round(est_gvw - gt_gvw_f, 3)

            vol_abs_errors.append(abs(vol_err))
            vol_sq_errors.append(vol_err**2)
            if gt_vol_f > 0:
                vol_ape_list.append(abs(vol_err) / gt_vol_f * 100.0)

            weight_abs_errors.append(abs(weight_err))
            weight_sq_errors.append(weight_err**2)
            if gt_gvw_f > 0:
                weight_ape_list.append(abs(weight_err) / gt_gvw_f * 100.0)

            if gt_len is not None:
                len_abs_errors.append(abs(est_len - float(gt_len)))

            gt_overloaded = gt_gvw_f > legal_gvw
            pred_flagged = status == "FLAGGED_HOLD"
            if (gt_overloaded and pred_flagged) or (not gt_overloaded and not pred_flagged):
                correct_compliance_decisions += 1

        items.append(
            InspectionHistoryRow(
                inspection_id=str(row["inspection_id"]),
                timestamp_iso=str(row["timestamp_iso"]),
                sample_id=row["sample_id"],
                plate_number=str(row["plate_number"]),
                axle_type=str(row["axle_type"]),
                length_m=est_len,
                width_m=float(row["width_m"]),
                height_m=float(row["height_m"]),
                net_volume_m3=est_vol,
                material_name=str(row["material_name"]),
                bulk_density_t_m3=float(row["bulk_density_t_m3"]),
                net_weight_tons=float(row["net_weight_tons"]),
                gross_weight_tons=est_gvw,
                legal_gvw_tons=legal_gvw,
                confidence_score=float(row["confidence_score"]),
                compliance_status=status,
                depth_source=str(row["depth_source"]),
                gt_volume_m3=float(gt_vol) if gt_vol is not None else None,
                gt_gross_weight_tons=float(gt_gvw) if gt_gvw is not None else None,
                volume_error_m3=vol_err,
                weight_error_tons=weight_err,
            )
        )

    def safe_mean(values: List[float]) -> float:
        return round(sum(values) / len(values), 3) if values else 0.0

    def safe_rmse(sq_values: List[float]) -> float:
        return round(math.sqrt(sum(sq_values) / len(sq_values)), 3) if sq_values else 0.0

    odcr = (
        round((correct_compliance_decisions / evaluated_gt_count) * 100.0, 2)
        if evaluated_gt_count > 0
        else 100.0
    )

    summary = BenchmarkMetricsSummary(
        total_inspections=len(items),
        evaluated_with_gt_count=evaluated_gt_count,
        pass_count=pass_count,
        hold_count=hold_count,
        volume_mae_m3=safe_mean(vol_abs_errors),
        volume_rmse_m3=safe_rmse(vol_sq_errors),
        volume_mape_percent=round(safe_mean(vol_ape_list), 2),
        weight_mae_tons=safe_mean(weight_abs_errors),
        weight_rmse_tons=safe_rmse(weight_sq_errors),
        weight_mape_percent=round(safe_mean(weight_ape_list), 2),
        dimension_length_mae_m=safe_mean(len_abs_errors),
        overload_detection_compliance_rate_percent=odcr,
    )

    return HistoryListResponse(summary=summary, items=items)
