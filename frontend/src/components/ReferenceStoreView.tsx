import React from "react";
import { BookOpen, Database, Truck } from "lucide-react";
import { ReferenceStoresResponse } from "../types/inspection";

interface ReferenceStoreViewProps {
    stores: ReferenceStoresResponse | null;
}

export const ReferenceStoreView: React.FC<ReferenceStoreViewProps> = ({ stores }) => {
    if (!stores) {
        return null;
    }

    return (
        <div className="space-y-6">
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
                {/* C_mat: Material Bulk Density Store */}
                <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-5">
                    <div className="flex items-center gap-2 mb-3">
                        <Database className="w-5 h-5 text-amber-400" />
                        <h2 className="text-sm font-bold uppercase tracking-wider text-white">
                            Material Bulk Density Reference Store (C_mat)
                        </h2>
                    </div>
                    <p className="text-xs text-slate-400 mb-4">
                        Physical bulk density (ρ in t/m³) and gravitational settling compaction factors
                        used by <code className="text-cyan-300">weight_validator.py</code> to compute
                        Net Payload Weight <code className="text-cyan-300">M_net = V_net × ρ_hat × c</code>.
                    </p>
                    <div className="overflow-x-auto">
                        <table className="w-full text-left border-collapse text-xs font-mono">
                            <thead>
                                <tr className="border-b border-slate-800 text-slate-400 uppercase text-[11px]">
                                    <th className="py-2.5 px-3">Material ID</th>
                                    <th className="py-2.5 px-3">ERP Code</th>
                                    <th className="py-2.5 px-3">Density ρ (t/m³)</th>
                                    <th className="py-2.5 px-3">Compaction</th>
                                    <th className="py-2.5 px-3">Eff. Density</th>
                                </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-800/80">
                                {stores.materials.map((mat) => (
                                    <tr key={mat.material_id} className="hover:bg-slate-800/40">
                                        <td className="py-2.5 px-3 font-sans font-medium text-slate-200 flex items-center gap-2">
                                            <span
                                                className="w-3 h-3 rounded-full inline-block"
                                                style={{ backgroundColor: mat.color_hex }}
                                            />
                                            {mat.display_name}
                                        </td>
                                        <td className="py-2.5 px-3 text-cyan-300">
                                            {mat.erp_material_code}
                                        </td>
                                        <td className="py-2.5 px-3 text-amber-300 font-bold">
                                            {mat.bulk_density_t_m3.toFixed(2)}
                                        </td>
                                        <td className="py-2.5 px-3 text-slate-300">
                                            ×{mat.compaction_factor.toFixed(2)}
                                        </td>
                                        <td className="py-2.5 px-3 text-emerald-300 font-bold">
                                            {(mat.bulk_density_t_m3 * mat.compaction_factor).toFixed(3)} t/m³
                                        </td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                </div>

                {/* C_veh: Vehicle Axle & Tare Reference Store */}
                <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-5">
                    <div className="flex items-center gap-2 mb-3">
                        <Truck className="w-5 h-5 text-cyan-400" />
                        <h2 className="text-sm font-bold uppercase tracking-wider text-white">
                            Vehicle Axle, Tare & Legal GVW Store (C_veh)
                        </h2>
                    </div>
                    <p className="text-xs text-slate-400 mb-4">
                        Standardized empty tare weights (<code className="text-cyan-300">M_tare</code>),
                        maximum legal Gross Vehicle Weights (GVW), and dimensional clearance limits
                        by detected axle count.
                    </p>
                    <div className="overflow-x-auto">
                        <table className="w-full text-left border-collapse text-xs font-mono">
                            <thead>
                                <tr className="border-b border-slate-800 text-slate-400 uppercase text-[11px]">
                                    <th className="py-2.5 px-3">Axle Config</th>
                                    <th className="py-2.5 px-3">Tare (M_tare)</th>
                                    <th className="py-2.5 px-3">Legal GVW</th>
                                    <th className="py-2.5 px-3">Max Length</th>
                                    <th className="py-2.5 px-3">Max Height</th>
                                    <th className="py-2.5 px-3">Floor Z_floor</th>
                                </tr>
                            </thead>
                            <tbody className="divide-y divide-slate-800/80">
                                {stores.vehicles.map((veh) => (
                                    <tr key={veh.axle_type} className="hover:bg-slate-800/40">
                                        <td className="py-2.5 px-3 font-bold text-cyan-300">
                                            {veh.axle_type.toUpperCase()}
                                        </td>
                                        <td className="py-2.5 px-3 text-slate-200">
                                            {veh.tare_weight_tons.toFixed(1)} t
                                        </td>
                                        <td className="py-2.5 px-3 text-emerald-300 font-bold">
                                            ≤ {veh.legal_gvw_tons.toFixed(1)} t
                                        </td>
                                        <td className="py-2.5 px-3 text-slate-300">
                                            {veh.max_length_m.toFixed(1)} m
                                        </td>
                                        <td className="py-2.5 px-3 text-slate-300">
                                            {veh.max_height_m.toFixed(1)} m
                                        </td>
                                        <td className="py-2.5 px-3 text-amber-300">
                                            {veh.default_bed_floor_height_m.toFixed(2)} m
                                        </td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>
                </div>
            </div>

            {/* 8-Stage Mathematical Metrology Pipeline Summary */}
            <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-5">
                <div className="flex items-center gap-2 mb-3">
                    <BookOpen className="w-5 h-5 text-purple-400" />
                    <h3 className="text-sm font-bold uppercase tracking-wider text-white">
                        8-Stage 2D-to-3D Computer Vision & Metrology Pipeline Architecture
                    </h3>
                </div>
                <div className="grid grid-cols-1 md:grid-cols-4 gap-4 text-xs text-slate-300">
                    <div className="p-3.5 rounded-lg bg-slate-950/80 border border-slate-800 space-y-1">
                        <div className="font-mono font-bold text-cyan-300">
                            Stage 1–2: YOLO11 Seg & 2D-to-3D Depth
                        </div>
                        <p className="text-slate-400">
                            Segments <code className="text-slate-200">truck_cabin</code>,{" "}
                            <code className="text-slate-200">truck_bed</code>,{" "}
                            <code className="text-slate-200">wheel_axle</code>, and{" "}
                            <code className="text-slate-200">cargo_surface</code>. Projects 3D LiDAR{" "}
                            <code className="text-slate-200">.bin/.ply</code> or synthesizes metric 3D
                            point cloud via Monocular Depth-Anything-V2 fallback.
                        </p>
                    </div>
                    <div className="p-3.5 rounded-lg bg-slate-950/80 border border-slate-800 space-y-1">
                        <div className="font-mono font-bold text-amber-300">
                            Stage 3–4: Voxel Filter & RANSAC Leveling
                        </div>
                        <p className="text-slate-400">
                            Applies 0.02m Voxel Grid Downsampling, Statistical Outlier Removal (k=20,
                            std=2.0), and RANSAC ground plane fitting with Rodrigues&apos; rotation
                            alignment to level the road plane to Z = 0.
                        </p>
                    </div>
                    <div className="p-3.5 rounded-lg bg-slate-950/80 border border-slate-800 space-y-1">
                        <div className="font-mono font-bold text-emerald-300">
                            Stage 5–6: 2.5D PCA OBB & 0.05m DEM Volume
                        </div>
                        <p className="text-slate-400">
                            Extracts L × W × H via 2.5D PCA Covariance Eigenvalue OBB with P99.5–P0.5
                            clamping. Integrates differential cargo column heights{" "}
                            <code className="text-slate-200">max(0, Z_surf - Z_floor) · dA</code> over a
                            Delaunay-interpolated 0.05m × 0.05m DEM grid.
                        </p>
                    </div>
                    <div className="p-3.5 rounded-lg bg-slate-950/80 border border-slate-800 space-y-1">
                        <div className="font-mono font-bold text-purple-300">
                            Stage 7–8: Density, GVW & SAP GRN Receipt
                        </div>
                        <p className="text-slate-400">
                            Computes probability-weighted bulk density{" "}
                            <code className="text-slate-200">ρ_hat</code>, payload{" "}
                            <code className="text-slate-200">M_net</code>, gross weight{" "}
                            <code className="text-slate-200">M_gross</code>, composite confidence{" "}
                            <code className="text-slate-200">S_conf</code>, and issues automated ERP GRN.
                        </p>
                    </div>
                </div>
            </div>
        </div>
    );
};
