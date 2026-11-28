"""
End-to-End Verification Script for the AI 3D Gate Truck Inspection System.
Tests:
1. Benchmark Sample Gallery loading (`GET /api/v1/samples`)
2. Full 3D LiDAR `.bin` Inspection (`POST /api/v1/inspect`)
3. 2D-Only Image Upload with Monocular Depth Fallback (`POST /api/v1/inspect` without point_cloud_file)
4. History & Thesis Benchmark Metrics (`GET /api/v1/history` -> MAE, RMSE, MAPE, ODCR)
5. CSV Evaluation Export (`GET /api/v1/history/export-csv`)
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = PROJECT_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi.testclient import TestClient  # type: ignore
from app.main import app  # type: ignore


def run_verification() -> None:
    with TestClient(app) as client:
        # 1. Check health
        health_res = client.get("/health")
        assert health_res.status_code == 200, f"Health check failed: {health_res.text}"
        print("[PASS] 1. Health check endpoint (/health)")

        # 2. Check preloaded sample gallery
        samples_res = client.get("/api/v1/samples")
        assert samples_res.status_code == 200
        samples = samples_res.json()
        assert len(samples) >= 6, f"Expected >= 6 samples, got {len(samples)}"
        print(f"[PASS] 2. Loaded {len(samples)} benchmark truck samples (/api/v1/samples)")

        # 3. Test 3D LiDAR Inspection via multipart upload (GATE-001)
        sample_1_side = PROJECT_ROOT / "data" / "samples" / "GATE-001_side.png"
        sample_1_cargo = PROJECT_ROOT / "data" / "samples" / "GATE-001_cargo.png"
        sample_1_lidar = PROJECT_ROOT / "data" / "samples" / "GATE-001_lidar.bin"

        with (
            sample_1_side.open("rb") as f_side,
            sample_1_cargo.open("rb") as f_cargo,
            sample_1_lidar.open("rb") as f_lidar,
        ):
            inspect_3d_res = client.post(
                "/api/v1/inspect",
                data={
                    "plate_number": "29H-482.19",
                    "sample_id": "GATE-001",
                    "force_monocular_depth": "false",
                },
                files={
                    "side_image": ("GATE-001_side.png", f_side, "image/png"),
                    "top_cargo_image": ("GATE-001_cargo.png", f_cargo, "image/png"),
                    "point_cloud_file": ("GATE-001_lidar.bin", f_lidar, "application/octet-stream"),
                },
            )
        assert inspect_3d_res.status_code == 200, inspect_3d_res.text
        res_3d = inspect_3d_res.json()
        print(
            f"[PASS] 3. 3D LiDAR Inspection (GATE-001): "
            f"L={res_3d['dimensions']['length_m']}m, W={res_3d['dimensions']['width_m']}m, H={res_3d['dimensions']['height_m']}m | "
            f"V_net={res_3d['cargo_volume']['net_volume_m3']} m3 | "
            f"Material={res_3d['material']['display_name']} | "
            f"GVW={res_3d['weight']['gross_vehicle_weight_tons']}t | "
            f"Status={res_3d['compliance']['status']}"
        )

        # 4. Test 2D-Only Image Upload (Monocular Depth Fallback without LiDAR file!)
        with sample_1_side.open("rb") as f_side_only:
            inspect_2d_res = client.post(
                "/api/v1/inspect",
                data={
                    "plate_number": "29H-2D-DEMO",
                    "force_monocular_depth": "true",
                },
                files={
                    "side_image": ("GATE-001_side.png", f_side_only, "image/png"),
                },
            )
        assert inspect_2d_res.status_code == 200, inspect_2d_res.text
        res_2d = inspect_2d_res.json()
        print(
            f"[PASS] 4. 2D-Only Monocular Depth Fallback Inspection: "
            f"Source='{res_2d['depth_source']}' | "
            f"L={res_2d['dimensions']['length_m']}m, W={res_2d['dimensions']['width_m']}m, H={res_2d['dimensions']['height_m']}m | "
            f"V_net={res_2d['cargo_volume']['net_volume_m3']} m3 | "
            f"GVW={res_2d['weight']['gross_vehicle_weight_tons']}t | "
            f"PointCloud={len(res_2d['point_cloud_preview'])} pts"
        )

        # 5. Check History & Evaluation Metrics + CSV Export
        hist_res = client.get("/api/v1/history")
        assert hist_res.status_code == 200
        summary = hist_res.json()["summary"]
        print(
            f"[PASS] 5. Benchmark Metrics (/api/v1/history): "
            f"Vol MAE={summary['volume_mae_m3']} m3, Vol MAPE={summary['volume_mape_percent']}%, "
            f"Weight MAE={summary['weight_mae_tons']}t, Weight MAPE={summary['weight_mape_percent']}%, "
            f"ODCR={summary['overload_detection_compliance_rate_percent']}%"
        )

        csv_res = client.get("/api/v1/history/export-csv")
        assert csv_res.status_code == 200
        assert "THESIS CHAPTER 4 BENCHMARK EVALUATION SUMMARY" in csv_res.text
        print("[PASS] 6. Thesis Chapter 4 CSV Export (/api/v1/history/export-csv)")


if __name__ == "__main__":
    run_verification()
