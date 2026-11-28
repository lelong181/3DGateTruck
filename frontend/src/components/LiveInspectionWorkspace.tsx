import React, { useState } from "react";
import {
    AlertTriangle,
    Box,
    CheckCircle2,
    ChevronDown,
    ChevronUp,
    Copy,
    Cpu,
    Download,
    FileCode2,
    Gauge,
    Image as ImageIcon,
    Layers,
    Play,
    Ruler,
    Scale,
    ShieldAlert,
    ShieldCheck,
    Sparkles,
    Truck,
    Upload
} from "lucide-react";
import {
    InspectRequestOptions,
    runTruckInspection
} from "../api/inspectionApi";
import {
    InspectionFullResponse,
    SampleTruckItem
} from "../types/inspection";
import { PointCloudAndDemViewer } from "./PointCloudAndDemViewer";

interface LiveInspectionWorkspaceProps {
    samples: SampleTruckItem[];
    currentResult: InspectionFullResponse | null;
    onInspectionSuccess: (result: InspectionFullResponse) => void;
}

export const LiveInspectionWorkspace: React.FC<LiveInspectionWorkspaceProps> = ({
    samples,
    currentResult,
    onInspectionSuccess
}) => {
    const [sideImageFile, setSideImageFile] = useState<File | null>(null);
    const [topCargoFile, setTopCargoFile] = useState<File | null>(null);
    const [pointCloudFile, setPointCloudFile] = useState<File | null>(null);
    const [selectedSampleId, setSelectedSampleId] = useState<string>(
        samples[0]?.sample_id ?? "GATE-001"
    );
    const [plateNumberInput, setPlateNumberInput] = useState<string>("");
    const [axleOverride, setAxleOverride] = useState<string>("auto");
    const [bedFloorInput, setBedFloorInput] = useState<string>("");
    const [forceMonocularDepth, setForceMonocularDepth] = useState<boolean>(false);

    const [isInspecting, setIsInspecting] = useState<boolean>(false);
    const [errorMessage, setErrorMessage] = useState<string | null>(null);
    const [isErpJsonOpen, setIsErpJsonOpen] = useState<boolean>(true);
    const [copiedJson, setCopiedJson] = useState<boolean>(false);

    const executeInspection = async (options: InspectRequestOptions) => {
        setIsInspecting(true);
        setErrorMessage(null);
        try {
            const response = await runTruckInspection(options);
            onInspectionSuccess(response);
        } catch (err) {
            const message = err instanceof Error ? err.message : "Failed to run inspection pipeline.";
            setErrorMessage(message);
        } finally {
            setIsInspecting(false);
        }
    };

    const handleQuickSampleClick = (sample: SampleTruckItem) => {
        setSelectedSampleId(sample.sample_id);
        setSideImageFile(null);
        setTopCargoFile(null);
        setPointCloudFile(null);
        void executeInspection({
            sampleId: sample.sample_id,
            plateNumber: sample.plate_number,
            forceMonocularDepth
        });
    };

    const handleCustomUploadSubmit = (event: React.FormEvent) => {
        event.preventDefault();
        const parsedAxle = axleOverride !== "auto" ? Number(axleOverride) : null;
        const parsedFloor =
            bedFloorInput.trim() !== "" && !Number.isNaN(Number(bedFloorInput))
                ? Number(bedFloorInput)
                : null;

        void executeInspection({
            sideImageFile,
            topCargoImageFile: topCargoFile,
            pointCloudFile,
            sampleId: sideImageFile ? null : selectedSampleId,
            plateNumber: plateNumberInput,
            axleOverride: parsedAxle,
            bedFloorHeight: parsedFloor,
            forceMonocularDepth
        });
    };

    const handleCopyErpJson = () => {
        if (!currentResult) {
            return;
        }
        const jsonString = JSON.stringify(currentResult.erp_grn_receipt, null, 4);
        void navigator.clipboard.writeText(jsonString);
        setCopiedJson(true);
        setTimeout(() => setCopiedJson(false), 2000);
    };

    const handleDownloadErpJson = () => {
        if (!currentResult) {
            return;
        }
        const jsonString = JSON.stringify(currentResult.erp_grn_receipt, null, 4);
        const blob = new Blob([jsonString], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const anchor = document.createElement("a");
        anchor.href = url;
        anchor.download = `${currentResult.erp_grn_receipt.grn_number}.json`;
        anchor.click();
        URL.revokeObjectURL(url);
    };

    const isPass = currentResult?.compliance.status === "PASS_AUTO_GRN";

    return (
        <div className="space-y-6">
            {/* Top Control Panel: 1-Click Sample Gallery + Drag-and-Drop Multimodal Uploader */}
            <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
                {/* Left 7 Cols: Quick Test from Benchmark Dataset Samples */}
                <div className="xl:col-span-7 bg-slate-900/90 border border-slate-800 rounded-xl p-4 flex flex-col justify-between">
                    <div>
                        <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                            <div className="flex items-center gap-2">
                                <Sparkles className="w-4 h-4 text-cyan-400" />
                                <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
                                    1-Click Quick Test — Preloaded Gate Benchmark Samples
                                </h2>
                            </div>
                            <label className="flex items-center gap-2 text-xs text-amber-300 bg-amber-950/50 border border-amber-700/50 px-2.5 py-1 rounded-lg cursor-pointer">
                                <input
                                    type="checkbox"
                                    checked={forceMonocularDepth}
                                    onChange={(e) => setForceMonocularDepth(e.target.checked)}
                                    className="rounded border-amber-600 text-amber-500 focus:ring-0"
                                />
                                <span>2D-Only Monocular AI Depth Mode (Depth-Anything-V2)</span>
                            </label>
                        </div>

                        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2.5">
                            {samples.map((sample) => {
                                const isSelected =
                                    currentResult?.sample_id === sample.sample_id ||
                                    (!currentResult && selectedSampleId === sample.sample_id);
                                const samplePass = sample.expected_status === "PASS_AUTO_GRN";

                                return (
                                    <button
                                        key={sample.sample_id}
                                        type="button"
                                        disabled={isInspecting}
                                        onClick={() => handleQuickSampleClick(sample)}
                                        className={`group text-left p-2.5 rounded-lg border transition flex flex-col justify-between ${
                                            isSelected
                                                ? "bg-cyan-950/60 border-cyan-500/80 ring-1 ring-cyan-500/50"
                                                : "bg-slate-950/70 border-slate-800 hover:border-slate-700 hover:bg-slate-900"
                                        }`}
                                    >
                                        <div>
                                            <div className="flex items-center justify-between gap-1 mb-1">
                                                <span className="text-xs font-mono font-bold text-cyan-300">
                                                    {sample.sample_id} • {sample.plate_number}
                                                </span>
                                                <span
                                                    className={`text-[10px] font-mono px-1.5 py-0.5 rounded font-semibold ${
                                                        samplePass
                                                            ? "bg-emerald-950/90 text-emerald-300 border border-emerald-700/60"
                                                            : "bg-rose-950/90 text-rose-300 border border-rose-700/60"
                                                    }`}
                                                >
                                                    {samplePass ? "LEGAL" : "OVERLOAD"}
                                                </span>
                                            </div>
                                            <p className="text-xs font-medium text-slate-200 line-clamp-1">
                                                {sample.material_display_name}
                                            </p>
                                        </div>

                                        <div className="mt-2 pt-1.5 border-t border-slate-800/80 flex items-center justify-between text-[11px] font-mono text-slate-400">
                                            <span>{sample.axle_type}</span>
                                            <span>V:{sample.gt_cargo_volume_m3.toFixed(1)}m³</span>
                                            <span>GVW:{sample.gt_gross_weight_tons.toFixed(1)}t</span>
                                        </div>
                                    </button>
                                );
                            })}
                        </div>
                    </div>

                    <div className="mt-3 pt-2.5 border-t border-slate-800/80 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
                        <span>
                            Click any truck above to execute the 8-stage 2D-to-3D CV pipeline immediately.
                        </span>
                        <span className="font-mono text-cyan-400">
                            {forceMonocularDepth
                                ? "Mode: 2D Photo -> Monocular 3D Point Cloud Synthesis"
                                : "Mode: 2D Photo + Calibrated 3D Velodyne LiDAR (.bin)"}
                        </span>
                    </div>
                </div>

                {/* Right 5 Cols: Custom Truck Image & Optional 3D Point Cloud Uploader */}
                <form
                    onSubmit={handleCustomUploadSubmit}
                    className="xl:col-span-5 bg-slate-900/90 border border-slate-800 rounded-xl p-4 flex flex-col justify-between space-y-3"
                >
                    <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2">
                            <Upload className="w-4 h-4 text-cyan-400" />
                            <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
                                Custom Gate Camera / LiDAR Upload
                            </h2>
                        </div>
                        <span className="text-[11px] font-mono text-slate-400">
                            2D .jpg/.png + Optional .bin/.ply
                        </span>
                    </div>

                    <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                        {/* Side Truck Image Upload */}
                        <label className="flex flex-col items-center justify-center p-2.5 rounded-lg border border-dashed border-slate-700 hover:border-cyan-500/70 bg-slate-950/60 cursor-pointer text-center transition">
                            <ImageIcon className="w-5 h-5 text-cyan-400 mb-1" />
                            <span className="text-xs font-medium text-slate-200">
                                Side Truck Photo *
                            </span>
                            <span className="text-[10px] font-mono text-slate-400 truncate max-w-full mt-0.5">
                                {sideImageFile ? sideImageFile.name : "Any .jpg / .png"}
                            </span>
                            <input
                                type="file"
                                accept="image/*"
                                onChange={(e) => setSideImageFile(e.target.files?.[0] ?? null)}
                                className="hidden"
                            />
                        </label>

                        {/* Top-Down Cargo Image Upload */}
                        <label className="flex flex-col items-center justify-center p-2.5 rounded-lg border border-dashed border-slate-700 hover:border-amber-500/70 bg-slate-950/60 cursor-pointer text-center transition">
                            <Layers className="w-5 h-5 text-amber-400 mb-1" />
                            <span className="text-xs font-medium text-slate-200">
                                Top Cargo View
                            </span>
                            <span className="text-[10px] font-mono text-slate-400 truncate max-w-full mt-0.5">
                                {topCargoFile ? topCargoFile.name : "Optional .jpg/.png"}
                            </span>
                            <input
                                type="file"
                                accept="image/*"
                                onChange={(e) => setTopCargoFile(e.target.files?.[0] ?? null)}
                                className="hidden"
                            />
                        </label>

                        {/* Optional 3D Point Cloud Upload */}
                        <label className="flex flex-col items-center justify-center p-2.5 rounded-lg border border-dashed border-slate-700 hover:border-emerald-500/70 bg-slate-950/60 cursor-pointer text-center transition">
                            <Box className="w-5 h-5 text-emerald-400 mb-1" />
                            <span className="text-xs font-medium text-slate-200">
                                3D LiDAR / Depth
                            </span>
                            <span className="text-[10px] font-mono text-slate-400 truncate max-w-full mt-0.5">
                                {pointCloudFile ? pointCloudFile.name : "Optional (Auto 2D->3D)"}
                            </span>
                            <input
                                type="file"
                                accept=".bin,.ply,.png"
                                onChange={(e) => setPointCloudFile(e.target.files?.[0] ?? null)}
                                className="hidden"
                            />
                        </label>
                    </div>

                    {/* Optional Overrides Row */}
                    <div className="grid grid-cols-3 gap-2">
                        <div>
                            <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                                Plate Number
                            </label>
                            <input
                                type="text"
                                placeholder="e.g. 29H-482.19"
                                value={plateNumberInput}
                                onChange={(e) => setPlateNumberInput(e.target.value)}
                                className="w-full px-2.5 py-1.5 rounded bg-slate-950 border border-slate-800 text-xs font-mono text-slate-200 focus:outline-none focus:border-cyan-500"
                            />
                        </div>
                        <div>
                            <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                                Axle Config
                            </label>
                            <select
                                value={axleOverride}
                                onChange={(e) => setAxleOverride(e.target.value)}
                                className="w-full px-2 py-1.5 rounded bg-slate-950 border border-slate-800 text-xs font-mono text-slate-200 focus:outline-none focus:border-cyan-500"
                            >
                                <option value="auto">Auto-Detect (YOLO)</option>
                                <option value="2">2-Axle (16.0t GVW)</option>
                                <option value="3">3-Axle (24.0t GVW)</option>
                                <option value="4">4-Axle (30.0t GVW)</option>
                                <option value="5">5-Axle (44.0t GVW)</option>
                            </select>
                        </div>
                        <div>
                            <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                                Bed Floor Z (m)
                            </label>
                            <input
                                type="number"
                                step="0.05"
                                placeholder="Auto (1.35m)"
                                value={bedFloorInput}
                                onChange={(e) => setBedFloorInput(e.target.value)}
                                className="w-full px-2.5 py-1.5 rounded bg-slate-950 border border-slate-800 text-xs font-mono text-slate-200 focus:outline-none focus:border-cyan-500"
                            />
                        </div>
                    </div>

                    <button
                        type="submit"
                        disabled={isInspecting}
                        className="w-full py-2 px-4 rounded-lg bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-500 hover:to-blue-500 disabled:opacity-50 text-white font-semibold text-xs uppercase tracking-wider flex items-center justify-center gap-2 shadow-lg shadow-cyan-950/50 transition"
                    >
                        <Play className="w-4 h-4 fill-current" />
                        {isInspecting
                            ? "Running 2D-to-3D Metrology Pipeline..."
                            : sideImageFile
                              ? "Run AI 3D Inspection on Uploaded Image"
                              : `Run Inspection (${selectedSampleId})`}
                    </button>
                </form>
            </div>

            {errorMessage && (
                <div className="p-3.5 rounded-xl bg-rose-950/80 border border-rose-700 text-rose-200 text-xs flex items-center gap-2.5">
                    <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
                    <span>{errorMessage}</span>
                </div>
            )}

            {currentResult && (
                <>
                    {/* Gate Barrier Action Banner */}
                    <div
                        className={`p-4 rounded-xl border flex flex-wrap items-center justify-between gap-4 ${
                            isPass
                                ? "bg-emerald-950/45 border-emerald-600/70"
                                : "bg-rose-950/50 border-rose-600/80"
                        }`}
                    >
                        <div className="flex items-center gap-3.5">
                            <div
                                className={`p-3 rounded-xl ${
                                    isPass
                                        ? "bg-emerald-500/20 text-emerald-300 border border-emerald-500/40"
                                        : "bg-rose-500/20 text-rose-300 border border-rose-500/40"
                                }`}
                            >
                                {isPass ? (
                                    <ShieldCheck className="w-7 h-7" />
                                ) : (
                                    <ShieldAlert className="w-7 h-7" />
                                )}
                            </div>
                            <div>
                                <div className="flex items-center gap-2.5">
                                    <span
                                        className={`text-lg font-extrabold tracking-wide ${
                                            isPass ? "text-emerald-300" : "text-rose-300"
                                        }`}
                                    >
                                        {currentResult.compliance.gate_action}
                                    </span>
                                    <span className="text-xs font-mono px-2 py-0.5 rounded bg-slate-900/90 text-slate-200 border border-slate-700">
                                        {currentResult.compliance.status}
                                    </span>
                                </div>
                                <p className="text-xs text-slate-300 mt-0.5 font-mono">
                                    Inspection ID: {currentResult.inspection_id} • Plate:{" "}
                                    <strong className="text-white">{currentResult.plate_number}</strong> •
                                    Config: {currentResult.weight.axle_type.toUpperCase()} • Latency:{" "}
                                    {currentResult.processing_time_ms.toFixed(1)} ms
                                </p>
                            </div>
                        </div>

                        {/* Composite Confidence Badge */}
                        <div className="flex items-center gap-4 bg-slate-950/75 border border-slate-800 px-4 py-2.5 rounded-xl">
                            <div>
                                <div className="text-[10px] font-mono uppercase text-slate-400">
                                    Composite Confidence (S_conf)
                                </div>
                                <div className="text-xl font-mono font-bold text-cyan-300">
                                    {(currentResult.compliance.composite_confidence_score * 100).toFixed(1)}%
                                </div>
                            </div>
                            <div className="text-[11px] font-mono text-slate-400 border-l border-slate-800 pl-3 space-y-0.5">
                                <div>
                                    0.35·Mask: {(currentResult.compliance.mask_confidence * 100).toFixed(1)}%
                                </div>
                                <div>
                                    0.40·DEM: {(currentResult.compliance.dem_completeness_score * 100).toFixed(1)}%
                                </div>
                                <div>
                                    0.25·Mat: {(currentResult.compliance.material_confidence * 100).toFixed(1)}%
                                </div>
                            </div>
                        </div>
                    </div>

                    {/* 4 Key Metrology Metric Cards */}
                    <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
                        {/* Card 1: Vehicle Dimensions (L x W x H) */}
                        <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                            <div className="flex items-center justify-between text-xs text-slate-400 mb-1.5">
                                <span className="font-semibold uppercase tracking-wider">
                                    1. Vehicle Dimensions (OBB)
                                </span>
                                <Ruler className="w-4 h-4 text-cyan-400" />
                            </div>
                            <div className="text-2xl font-mono font-bold text-white">
                                {currentResult.dimensions.length_m.toFixed(2)} ×{" "}
                                {currentResult.dimensions.width_m.toFixed(2)} ×{" "}
                                {currentResult.dimensions.height_m.toFixed(2)}{" "}
                                <span className="text-sm font-normal text-slate-400">m</span>
                            </div>
                            <div className="mt-2 pt-2 border-t border-slate-800/80 flex items-center justify-between text-xs font-mono text-slate-400">
                                <span>
                                    Limit: {currentResult.dimensions.max_legal_length_m}×
                                    {currentResult.dimensions.max_legal_width_m}×
                                    {currentResult.dimensions.max_legal_height_m}m
                                </span>
                                <span className="text-cyan-300">
                                    Bed: {currentResult.dimensions.bed_length_m}×
                                    {currentResult.dimensions.bed_width_m}m
                                </span>
                            </div>
                        </div>

                        {/* Card 2: Net Cargo Volume (V_net) */}
                        <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                            <div className="flex items-center justify-between text-xs text-slate-400 mb-1.5">
                                <span className="font-semibold uppercase tracking-wider">
                                    2. Net Cargo Volume (V_net)
                                </span>
                                <Box className="w-4 h-4 text-amber-400" />
                            </div>
                            <div className="flex items-baseline gap-2">
                                <span className="text-2xl font-mono font-bold text-amber-300">
                                    {currentResult.cargo_volume.net_volume_m3.toFixed(2)}
                                </span>
                                <span className="text-sm font-mono text-slate-300">m³</span>
                                {currentResult.ground_truth && (
                                    <span className="ml-auto text-xs font-mono px-2 py-0.5 rounded bg-slate-800 text-emerald-300">
                                        GT: {currentResult.ground_truth.gt_cargo_volume_m3.toFixed(2)} m³ (
                                        {currentResult.ground_truth.volume_ape_percent.toFixed(1)}% err)
                                    </span>
                                )}
                            </div>
                            <div className="mt-2 pt-2 border-t border-slate-800/80 flex items-center justify-between text-xs font-mono text-slate-400">
                                <span>
                                    Mean Δh: {currentResult.cargo_volume.mean_cargo_depth_m.toFixed(2)}m
                                </span>
                                <span>
                                    Peak Z: {currentResult.cargo_volume.peak_cargo_height_m.toFixed(2)}m (
                                    {currentResult.cargo_volume.grid_resolution_m}m DEM)
                                </span>
                            </div>
                        </div>

                        {/* Card 3: Material Type & Bulk Density (rho) */}
                        <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                            <div className="flex items-center justify-between text-xs text-slate-400 mb-1.5">
                                <span className="font-semibold uppercase tracking-wider">
                                    3. Material & Bulk Density (ρ)
                                </span>
                                <Cpu className="w-4 h-4 text-purple-400" />
                            </div>
                            <div className="text-lg font-bold text-white truncate">
                                {currentResult.material.display_name}
                            </div>
                            <div className="mt-2 pt-2 border-t border-slate-800/80 flex items-center justify-between text-xs font-mono text-slate-300">
                                <span>
                                    ρ_hat:{" "}
                                    {currentResult.material.probability_weighted_density_t_m3.toFixed(2)}{" "}
                                    t/m³
                                </span>
                                <span>Compaction: ×{currentResult.material.compaction_factor}</span>
                                <span className="text-purple-300">
                                    Eff: {currentResult.material.Effective_density_t_m3.toFixed(2)} t/m³
                                </span>
                            </div>
                        </div>

                        {/* Card 4: Payload & Gross Vehicle Weight */}
                        <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-4">
                            <div className="flex items-center justify-between text-xs text-slate-400 mb-1.5">
                                <span className="font-semibold uppercase tracking-wider">
                                    4. Net & Gross Weight (GVW)
                                </span>
                                <Scale className="w-4 h-4 text-emerald-400" />
                            </div>
                            <div className="flex items-baseline gap-2">
                                <span
                                    className={`text-2xl font-mono font-bold ${
                                        currentResult.weight.overload_tons > 0
                                            ? "text-rose-400"
                                            : "text-emerald-300"
                                    }`}
                                >
                                    {currentResult.weight.gross_vehicle_weight_tons.toFixed(2)} t
                                </span>
                                <span className="text-xs font-mono text-slate-400">
                                    / {currentResult.weight.legal_gvw_limit_tons.toFixed(1)}t Legal
                                </span>
                            </div>
                            <div className="mt-2 pt-2 border-t border-slate-800/80 flex items-center justify-between text-xs font-mono text-slate-300">
                                <span>
                                    M_net: {currentResult.weight.net_payload_tons.toFixed(2)}t
                                </span>
                                <span>
                                    M_tare: {currentResult.weight.tare_weight_tons.toFixed(1)}t (
                                    {currentResult.weight.axle_type})
                                </span>
                            </div>
                        </div>
                    </div>

                    {/* Visual Results Split-View: Left 2D Segmentation Overlay | Right Interactive 3D Point Cloud & DEM */}
                    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                        {/* Left 6 Cols: 2D YOLO Segmentation Overlay + Cargo Surface Texture Classification */}
                        <div className="lg:col-span-6 bg-slate-900/90 border border-slate-800 rounded-xl overflow-hidden flex flex-col">
                            <div className="flex items-center justify-between px-4 py-2.5 bg-slate-900 border-b border-slate-800">
                                <div className="flex items-center gap-2">
                                    <Truck className="w-4 h-4 text-cyan-400" />
                                    <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                                        2D Segmentation Mask Overlay (Cabin • Bed • Axles • Cargo ROI)
                                    </span>
                                </div>
                                <span className="text-[11px] font-mono text-emerald-300 bg-emerald-950/80 border border-emerald-800 px-2 py-0.5 rounded">
                                    Mask Conf: {(currentResult.compliance.mask_confidence * 100).toFixed(1)}%
                                </span>
                            </div>

                            <div className="p-3 bg-slate-950 flex items-center justify-center">
                                <img
                                    src={currentResult.annotated_image_base64}
                                    alt="Annotated 2D Truck Segmentation"
                                    className="w-full max-h-[340px] object-contain rounded-lg border border-slate-800"
                                />
                            </div>

                            {/* Bottom sub-panel: Cropped Cargo Texture + Material Probability Distribution */}
                            <div className="p-3.5 border-t border-slate-800 grid grid-cols-1 sm:grid-cols-12 gap-3.5 items-center bg-slate-900/60">
                                <div className="sm:col-span-4 flex flex-col items-center">
                                    <div className="text-[10px] font-mono uppercase text-slate-400 mb-1">
                                        Segmented Cargo ROI Crop
                                    </div>
                                    <img
                                        src={currentResult.cargo_crop_base64}
                                        alt="Cropped Cargo Surface Texture"
                                        className="w-full h-24 object-cover rounded-lg border border-slate-700"
                                    />
                                </div>
                                <div className="sm:col-span-8 space-y-1.5">
                                    <div className="flex items-center justify-between text-xs">
                                        <span className="font-semibold text-slate-300">
                                            YOLO11-cls Material Texture Probabilities
                                        </span>
                                        <span className="font-mono text-cyan-300">
                                            Code: {currentResult.material.erp_material_code}
                                        </span>
                                    </div>
                                    {currentResult.material.class_probabilities.map((item) => (
                                        <div key={item.material_id} className="space-y-0.5">
                                            <div className="flex justify-between text-[11px] font-mono">
                                                <span className="text-slate-300">
                                                    {item.display_name} (ρ={item.bulk_density_t_m3} t/m³)
                                                </span>
                                                <span className="text-slate-200 font-semibold">
                                                    {(item.probability * 100).toFixed(1)}%
                                                </span>
                                            </div>
                                            <div className="w-full h-1.5 bg-slate-800 rounded-full overflow-hidden">
                                                <div
                                                    className="h-full bg-gradient-to-r from-cyan-500 to-amber-400 rounded-full"
                                                    style={{
                                                        width: `${Math.max(2, item.probability * 100)}%`
                                                    }}
                                                />
                                            </div>
                                        </div>
                                    ))}
                                </div>
                            </div>
                        </div>

                        {/* Right 6 Cols: Interactive 3D Point Cloud & 2.5D DEM Cargo Elevation Heatmap */}
                        <div className="lg:col-span-6">
                            <PointCloudAndDemViewer
                                points={currentResult.point_cloud_preview}
                                demHeatmap={currentResult.dem_heatmap}
                                dimensions={currentResult.dimensions}
                                cargoVolume={currentResult.cargo_volume}
                                depthSource={currentResult.depth_source}
                            />
                        </div>
                    </div>

                    {/* 3 Compliance Rules Breakdown + Expandable SAP/ERP Goods Receipt Note (GRN) JSON */}
                    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                        {/* Left 6 Cols: 3 Gate Safety & Compliance Rules */}
                        <div className="lg:col-span-6 bg-slate-900/90 border border-slate-800 rounded-xl p-4 space-y-3">
                            <div className="flex items-center justify-between">
                                <div className="flex items-center gap-2">
                                    <Gauge className="w-4 h-4 text-cyan-400" />
                                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                                        Automated 3-Rule Safety & Overload Compliance Audit
                                    </h3>
                                </div>
                                <span className="text-xs font-mono text-slate-400">
                                    {currentResult.compliance.rules.filter((r) => r.passed).length}/3 Rules Passed
                                </span>
                            </div>

                            <div className="space-y-2.5">
                                {currentResult.compliance.rules.map((rule) => (
                                    <div
                                        key={rule.rule_id}
                                        className={`p-3 rounded-lg border ${
                                            rule.passed
                                                ? "bg-slate-950/70 border-slate-800"
                                                : "bg-rose-950/40 border-rose-700/70"
                                        }`}
                                    >
                                        <div className="flex items-center justify-between gap-2">
                                            <div className="flex items-center gap-2">
                                                {rule.passed ? (
                                                    <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0" />
                                                ) : (
                                                    <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
                                                )}
                                                <span className="text-xs font-semibold text-slate-100">
                                                    {rule.rule_name}
                                                </span>
                                            </div>
                                            <span
                                                className={`text-[10px] font-mono px-2 py-0.5 rounded font-semibold ${
                                                    rule.passed
                                                        ? "bg-emerald-950 text-emerald-300 border border-emerald-800"
                                                        : "bg-rose-950 text-rose-300 border border-rose-700"
                                                }`}
                                            >
                                                {rule.passed ? "PASSED" : rule.severity}
                                            </span>
                                        </div>
                                        <div className="mt-1.5 grid grid-cols-2 gap-2 text-[11px] font-mono text-slate-300 bg-slate-900/80 px-2.5 py-1.5 rounded">
                                            <div>Measured: {rule.measured_value}</div>
                                            <div>Limit: {rule.threshold_value}</div>
                                        </div>
                                        <p className="mt-1.5 text-xs text-slate-400">{rule.detail}</p>
                                    </div>
                                ))}
                            </div>
                        </div>

                        {/* Right 6 Cols: Expandable ERP Goods Receipt Note (GRN) JSON Preview */}
                        <div className="lg:col-span-6 bg-slate-900/90 border border-slate-800 rounded-xl overflow-hidden flex flex-col">
                            <div className="flex items-center justify-between px-4 py-3 bg-slate-900 border-b border-slate-800">
                                <button
                                    type="button"
                                    onClick={() => setIsErpJsonOpen((prev) => !prev)}
                                    className="flex items-center gap-2 text-left"
                                >
                                    <FileCode2 className="w-4 h-4 text-cyan-400" />
                                    <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                                        SAP / ERP Goods Receipt Note (GRN) JSON Payload
                                    </span>
                                    {isErpJsonOpen ? (
                                        <ChevronUp className="w-4 h-4 text-slate-400" />
                                    ) : (
                                        <ChevronDown className="w-4 h-4 text-slate-400" />
                                    )}
                                </button>

                                <div className="flex items-center gap-2">
                                    <button
                                        type="button"
                                        onClick={handleCopyErpJson}
                                        className="flex items-center gap-1.5 px-2.5 py-1 rounded bg-slate-800 hover:bg-slate-700 text-xs font-mono text-slate-200 transition"
                                    >
                                        <Copy className="w-3.5 h-3.5" />
                                        {copiedJson ? "Copied!" : "Copy JSON"}
                                    </button>
                                    <button
                                        type="button"
                                        onClick={handleDownloadErpJson}
                                        className="flex items-center gap-1.5 px-2.5 py-1 rounded bg-cyan-600/20 hover:bg-cyan-600/30 border border-cyan-500/40 text-xs font-mono text-cyan-300 transition"
                                    >
                                        <Download className="w-3.5 h-3.5" />
                                        Download .json
                                    </button>
                                </div>
                            </div>

                            {isErpJsonOpen && (
                                <pre className="p-4 text-xs font-mono text-cyan-200 bg-slate-950/90 overflow-x-auto max-h-[310px] leading-relaxed">
                                    {JSON.stringify(currentResult.erp_grn_receipt, null, 4)}
                                </pre>
                            )}
                        </div>
                    </div>
                </>
            )}
        </div>
    );
};
