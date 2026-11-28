import React, { useState } from "react";
import {
    BarChart3,
    CheckCircle2,
    Download,
    PlayCircle,
    RefreshCw,
    ShieldAlert,
    Sparkles
} from "lucide-react";
import {
    getCsvExportUrl,
    runAllBenchmarkSamples
} from "../api/inspectionApi";
import { HistoryListResponse } from "../types/inspection";

interface HistoryBenchmarkViewProps {
    historyData: HistoryListResponse | null;
    onRefresh: () => void;
    onBatchUpdated: (updated: HistoryListResponse) => void;
}

export const HistoryBenchmarkView: React.FC<HistoryBenchmarkViewProps> = ({
    historyData,
    onRefresh,
    onBatchUpdated
}) => {
    const [isRunningBatch, setIsRunningBatch] = useState<boolean>(false);

    const handleRunBatch = async (forceMonocular: boolean) => {
        setIsRunningBatch(true);
        try {
            const updated = await runAllBenchmarkSamples(forceMonocular);
            onBatchUpdated(updated);
        } finally {
            setIsRunningBatch(false);
        }
    };

    const summary = historyData?.summary;
    const rows = historyData?.items ?? [];

    return (
        <div className="space-y-6">
            {/* Thesis Chapter 4 Evaluation Metrics Header Banner */}
            <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-5">
                <div className="flex flex-wrap items-center justify-between gap-3 mb-4">
                    <div>
                        <div className="flex items-center gap-2">
                            <BarChart3 className="w-5 h-5 text-cyan-400" />
                            <h2 className="text-base font-bold uppercase tracking-wider text-white">
                                Weighbridge / SAP ERP Gate Logs & Thesis Chapter 4 Benchmark Evaluation
                            </h2>
                        </div>
                        <p className="text-xs text-slate-400 mt-0.5">
                            Quantitative evaluation across Ground-Truth trucks: Mean Absolute Error (MAE),
                            Root Mean Square Error (RMSE), Mean Absolute Percentage Error (MAPE), and
                            Overload Detection & Compliance Rate (ODCR).
                        </p>
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                        <button
                            type="button"
                            disabled={isRunningBatch}
                            onClick={() => void handleRunBatch(false)}
                            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-white text-xs font-semibold transition"
                        >
                            <PlayCircle className="w-4 h-4" />
                            {isRunningBatch ? "Running Benchmark..." : "Run All 6 Samples (3D LiDAR)"}
                        </button>
                        <button
                            type="button"
                            disabled={isRunningBatch}
                            onClick={() => void handleRunBatch(true)}
                            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-amber-600/25 hover:bg-amber-600/35 border border-amber-500/50 disabled:opacity-50 text-amber-200 text-xs font-semibold transition"
                        >
                            <Sparkles className="w-4 h-4" />
                            Run All (2D Monocular Fallback)
                        </button>
                        <a
                            href={getCsvExportUrl()}
                            download
                            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600/25 hover:bg-emerald-600/35 border border-emerald-500/50 text-emerald-200 text-xs font-semibold transition"
                        >
                            <Download className="w-4 h-4" />
                            Export Evaluation CSV (Chapter 4)
                        </a>
                        <button
                            type="button"
                            onClick={onRefresh}
                            className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300"
                            title="Refresh Logs"
                        >
                            <RefreshCw className="w-4 h-4" />
                        </button>
                    </div>
                </div>

                {/* Statistical Evaluation Cards (MAE, RMSE, MAPE, ODCR) */}
                {summary && (
                    <div className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-8 gap-3">
                        <div className="p-3 rounded-lg bg-slate-950/80 border border-slate-800">
                            <div className="text-[10px] font-mono uppercase text-slate-400">
                                Total Gate Logs
                            </div>
                            <div className="text-xl font-mono font-bold text-white mt-0.5">
                                {summary.total_inspections}
                            </div>
                            <div className="text-[10px] font-mono text-slate-400">
                                {summary.pass_count} Pass / {summary.hold_count} Hold
                            </div>
                        </div>

                        <div className="p-3 rounded-lg bg-slate-950/80 border border-slate-800">
                            <div className="text-[10px] font-mono uppercase text-slate-400">
                                Volume MAE
                            </div>
                            <div className="text-xl font-mono font-bold text-cyan-300 mt-0.5">
                                {summary.volume_mae_m3.toFixed(3)}
                            </div>
                            <div className="text-[10px] font-mono text-slate-400">m³ abs error</div>
                        </div>

                        <div className="p-3 rounded-lg bg-slate-950/80 border border-slate-800">
                            <div className="text-[10px] font-mono uppercase text-slate-400">
                                Volume RMSE
                            </div>
                            <div className="text-xl font-mono font-bold text-cyan-300 mt-0.5">
                                {summary.volume_rmse_m3.toFixed(3)}
                            </div>
                            <div className="text-[10px] font-mono text-slate-400">m³ rms error</div>
                        </div>

                        <div className="p-3 rounded-lg bg-slate-950/80 border border-slate-800">
                            <div className="text-[10px] font-mono uppercase text-slate-400">
                                Volume MAPE
                            </div>
                            <div className="text-xl font-mono font-bold text-amber-300 mt-0.5">
                                {summary.volume_mape_percent.toFixed(2)}%
                            </div>
                            <div className="text-[10px] font-mono text-slate-400">mean % error</div>
                        </div>

                        <div className="p-3 rounded-lg bg-slate-950/80 border border-slate-800">
                            <div className="text-[10px] font-mono uppercase text-slate-400">
                                Weight MAE
                            </div>
                            <div className="text-xl font-mono font-bold text-emerald-300 mt-0.5">
                                {summary.weight_mae_tons.toFixed(3)}
                            </div>
                            <div className="text-[10px] font-mono text-slate-400">Tons abs error</div>
                        </div>

                        <div className="p-3 rounded-lg bg-slate-950/80 border border-slate-800">
                            <div className="text-[10px] font-mono uppercase text-slate-400">
                                Weight RMSE
                            </div>
                            <div className="text-xl font-mono font-bold text-emerald-300 mt-0.5">
                                {summary.weight_rmse_tons.toFixed(3)}
                            </div>
                            <div className="text-[10px] font-mono text-slate-400">Tons rms error</div>
                        </div>

                        <div className="p-3 rounded-lg bg-slate-950/80 border border-slate-800">
                            <div className="text-[10px] font-mono uppercase text-slate-400">
                                Weight MAPE
                            </div>
                            <div className="text-xl font-mono font-bold text-amber-300 mt-0.5">
                                {summary.weight_mape_percent.toFixed(2)}%
                            </div>
                            <div className="text-[10px] font-mono text-slate-400">GVW % error</div>
                        </div>

                        <div className="p-3 rounded-lg bg-emerald-950/40 border border-emerald-700/60">
                            <div className="text-[10px] font-mono uppercase text-emerald-300">
                                Overload ODCR
                            </div>
                            <div className="text-xl font-mono font-bold text-emerald-300 mt-0.5">
                                {summary.overload_detection_compliance_rate_percent.toFixed(1)}%
                            </div>
                            <div className="text-[10px] font-mono text-emerald-400">
                                Compliance accuracy
                            </div>
                        </div>
                    </div>
                )}
            </div>

            {/* Weighbridge / SAP ERP Gate Logs Table */}
            <div className="bg-slate-900/90 border border-slate-800 rounded-xl overflow-hidden">
                <div className="overflow-x-auto">
                    <table className="w-full text-left border-collapse">
                        <thead>
                            <tr className="bg-slate-950/90 border-b border-slate-800 text-[11px] font-mono uppercase text-slate-400">
                                <th className="py-3 px-3.5">Timestamp / ID</th>
                                <th className="py-3 px-3">Plate & Sample</th>
                                <th className="py-3 px-3">Axles</th>
                                <th className="py-3 px-3">3D Depth Source</th>
                                <th className="py-3 px-3">L × W × H (m)</th>
                                <th className="py-3 px-3">Est. V_net (GT)</th>
                                <th className="py-3 px-3">Material (ρ)</th>
                                <th className="py-3 px-3">Est. GVW (GT)</th>
                                <th className="py-3 px-3">S_conf</th>
                                <th className="py-3 px-3.5">Gate Status</th>
                            </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-800/80 text-xs font-mono">
                            {rows.map((row) => {
                                const isPass = row.compliance_status === "PASS_AUTO_GRN";
                                return (
                                    <tr
                                        key={row.inspection_id}
                                        className="hover:bg-slate-800/40 transition"
                                    >
                                        <td className="py-3 px-3.5">
                                            <div className="font-semibold text-slate-200">
                                                {row.inspection_id}
                                            </div>
                                            <div className="text-[10px] text-slate-400">
                                                {row.timestamp_iso.replace("T", " ").replace("Z", "")}
                                            </div>
                                        </td>
                                        <td className="py-3 px-3">
                                            <div className="font-bold text-cyan-300">
                                                {row.plate_number}
                                            </div>
                                            <div className="text-[10px] text-slate-400">
                                                {row.sample_id ?? "CUSTOM_UPLOAD"}
                                            </div>
                                        </td>
                                        <td className="py-3 px-3 text-slate-200">{row.axle_type}</td>
                                        <td className="py-3 px-3">
                                            <span className="text-[11px] px-2 py-0.5 rounded bg-slate-800 text-slate-300">
                                                {row.depth_source.includes("LiDAR")
                                                    ? "3D LiDAR (.bin)"
                                                    : "2D Monocular AI"}
                                            </span>
                                        </td>
                                        <td className="py-3 px-3 text-slate-200">
                                            {row.length_m.toFixed(2)}×{row.width_m.toFixed(2)}×
                                            {row.height_m.toFixed(2)}
                                        </td>
                                        <td className="py-3 px-3">
                                            <div className="font-bold text-amber-300">
                                                {row.net_volume_m3.toFixed(2)} m³
                                            </div>
                                            {row.gt_volume_m3 !== null && (
                                                <div className="text-[10px] text-slate-400">
                                                    GT: {row.gt_volume_m3.toFixed(2)}m³ (
                                                    {row.volume_error_m3 && row.volume_error_m3 >= 0
                                                        ? `+${row.volume_error_m3.toFixed(2)}`
                                                        : row.volume_error_m3?.toFixed(2)}
                                                    )
                                                </div>
                                            )}
                                        </td>
                                        <td className="py-3 px-3">
                                            <div className="text-slate-200 font-sans font-medium">
                                                {row.material_name}
                                            </div>
                                            <div className="text-[10px] text-slate-400">
                                                ρ_eff = {row.bulk_density_t_m3.toFixed(2)} t/m³
                                            </div>
                                        </td>
                                        <td className="py-3 px-3">
                                            <div
                                                className={`font-bold ${
                                                    row.gross_weight_tons > row.legal_gvw_tons
                                                        ? "text-rose-400"
                                                        : "text-emerald-300"
                                                }`}
                                            >
                                                {row.gross_weight_tons.toFixed(2)}t{" "}
                                                <span className="text-[10px] font-normal text-slate-400">
                                                    / {row.legal_gvw_tons.toFixed(0)}t
                                                </span>
                                            </div>
                                            {row.gt_gross_weight_tons !== null && (
                                                <div className="text-[10px] text-slate-400">
                                                    GT: {row.gt_gross_weight_tons.toFixed(2)}t
                                                </div>
                                            )}
                                        </td>
                                        <td className="py-3 px-3 text-cyan-300 font-semibold">
                                            {(row.confidence_score * 100).toFixed(1)}%
                                        </td>
                                        <td className="py-3 px-3.5">
                                            <span
                                                className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-[11px] font-semibold ${
                                                    isPass
                                                        ? "bg-emerald-950/90 text-emerald-300 border border-emerald-700/70"
                                                        : "bg-rose-950/90 text-rose-300 border border-rose-700/70"
                                                }`}
                                            >
                                                {isPass ? (
                                                    <CheckCircle2 className="w-3.5 h-3.5" />
                                                ) : (
                                                    <ShieldAlert className="w-3.5 h-3.5" />
                                                )}
                                                {row.compliance_status}
                                            </span>
                                        </td>
                                    </tr>
                                );
                            })}
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    );
};
