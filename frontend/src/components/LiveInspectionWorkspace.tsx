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
    Film,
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
    Upload,
    Video,
    Weight
} from "lucide-react";
import {
    InspectRequestOptions,
    InspectVideoRequestOptions,
    runTruckInspection,
    runVideoGateInspection
} from "../api/inspectionApi";
import {
    InspectionFullResponse,
    SampleTruckItem,
    VideoSampleItem
} from "../types/inspection";
import { PointCloudAndDemViewer } from "./PointCloudAndDemViewer";
import { VideoGateAnalysisPanel } from "./VideoGateAnalysisPanel";

interface LiveInspectionWorkspaceProps {
    samples: SampleTruckItem[];
    videoSamples: VideoSampleItem[];
    currentResult: InspectionFullResponse | null;
    onInspectionSuccess: (result: InspectionFullResponse) => void;
}

type InputSourceMode = "video" | "image_lidar";

export const LiveInspectionWorkspace: React.FC<LiveInspectionWorkspaceProps> = ({
    samples,
    videoSamples,
    currentResult,
    onInspectionSuccess
}) => {
    const [inputMode, setInputMode] = useState<InputSourceMode>("video");

    // Video Input State
    const [videoFile, setVideoFile] = useState<File | null>(null);
    const [videoTopCargoFile, setVideoTopCargoFile] = useState<File | null>(null);
    const [selectedVideoSampleId, setSelectedVideoSampleId] = useState<string>(
        videoSamples[1]?.sample_id ?? videoSamples[0]?.sample_id ?? "VID-002"
    );
    const [videoMaterialOverride, setVideoMaterialOverride] = useState<string>("auto");

    // Image / LiDAR Input State
    const [sideImageFile, setSideImageFile] = useState<File | null>(null);
    const [topCargoFile, setTopCargoFile] = useState<File | null>(null);
    const [pointCloudFile, setPointCloudFile] = useState<File | null>(null);
    const [selectedSampleId, setSelectedSampleId] = useState<string>(
        samples[0]?.sample_id ?? "GATE-001"
    );
    const [forceMonocularDepth, setForceMonocularDepth] = useState<boolean>(false);

    // Shared Overrides
    const [plateNumberInput, setPlateNumberInput] = useState<string>("");
    const [axleOverride, setAxleOverride] = useState<string>("auto");
    const [bedFloorInput, setBedFloorInput] = useState<string>("");

    const [isInspecting, setIsInspecting] = useState<boolean>(false);
    const [errorMessage, setErrorMessage] = useState<string | null>(null);
    const [isErpJsonOpen, setIsErpJsonOpen] = useState<boolean>(true);
    const [copiedJson, setCopiedJson] = useState<boolean>(false);

    const executeVideoInspection = async (options: InspectVideoRequestOptions) => {
        setIsInspecting(true);
        setErrorMessage(null);
        try {
            const response = await runVideoGateInspection(options);
            onInspectionSuccess(response);
        } catch (err) {
            const message = err instanceof Error ? err.message : "Failed to inspect gate video.";
            setErrorMessage(message);
        } finally {
            setIsInspecting(false);
        }
    };

    const executeImageInspection = async (options: InspectRequestOptions) => {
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

    const handleQuickVideoClick = (videoSample: VideoSampleItem) => {
        setSelectedVideoSampleId(videoSample.sample_id);
        setVideoFile(null);
        void executeVideoInspection({
            videoSampleId: videoSample.sample_id,
            plateNumber: videoSample.plate_number
        });
    };

    const handleVideoUploadSubmit = (event: React.FormEvent) => {
        event.preventDefault();
        const parsedAxle = axleOverride !== "auto" ? Number(axleOverride) : null;
        const parsedFloor =
            bedFloorInput.trim() !== "" && !Number.isNaN(Number(bedFloorInput))
                ? Number(bedFloorInput)
                : null;

        void executeVideoInspection({
            videoFile,
            topCargoImageFile: videoTopCargoFile,
            videoSampleId: videoFile ? null : selectedVideoSampleId,
            plateNumber: plateNumberInput,
            axleOverride: parsedAxle,
            bedFloorHeight: parsedFloor,
            materialOverride: videoMaterialOverride
        });
    };

    const handleQuickSampleClick = (sample: SampleTruckItem) => {
        setSelectedSampleId(sample.sample_id);
        setSideImageFile(null);
        setTopCargoFile(null);
        setPointCloudFile(null);
        void executeImageInspection({
            sampleId: sample.sample_id,
            plateNumber: sample.plate_number,
            forceMonocularDepth
        });
    };

    const handleCustomImageUploadSubmit = (event: React.FormEvent) => {
        event.preventDefault();
        const parsedAxle = axleOverride !== "auto" ? Number(axleOverride) : null;
        const parsedFloor =
            bedFloorInput.trim() !== "" && !Number.isNaN(Number(bedFloorInput))
                ? Number(bedFloorInput)
                : null;

        void executeImageInspection({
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
            {/* Input Mode Switcher Bar: Video Gate Input (Primary) vs Static Image/LiDAR Benchmark */}
            <div className="flex flex-wrap items-center justify-between gap-3 bg-slate-900/90 border border-slate-800 rounded-xl px-4 py-2.5">
                <div className="flex items-center gap-2">
                    <button
                        type="button"
                        onClick={() => setInputMode("video")}
                        className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-bold uppercase tracking-wider transition ${
                            inputMode === "video"
                                ? "bg-gradient-to-r from-cyan-600 to-blue-600 text-white shadow-lg shadow-cyan-950/60"
                                : "bg-slate-800/80 text-slate-300 hover:bg-slate-800"
                        }`}
                    >
                        <Film className="w-4 h-4" />
                        Đầu vào Video Qua Cổng (.mp4 / .webm / .avi)
                        <span className="px-1.5 py-0.5 rounded bg-slate-950/60 text-cyan-200 font-mono text-[10px]">
                            {videoSamples.length} Video Thật
                        </span>
                    </button>

                    <button
                        type="button"
                        onClick={() => setInputMode("image_lidar")}
                        className={`flex items-center gap-2 px-4 py-2 rounded-lg text-xs font-bold uppercase tracking-wider transition ${
                            inputMode === "image_lidar"
                                ? "bg-gradient-to-r from-cyan-600 to-blue-600 text-white shadow-lg shadow-cyan-950/60"
                                : "bg-slate-800/80 text-slate-300 hover:bg-slate-800"
                        }`}
                    >
                        <ImageIcon className="w-4 h-4" />
                        Ảnh Chụp Tĩnh / KITTI 3D LiDAR (.bin)
                        <span className="px-1.5 py-0.5 rounded bg-slate-950/60 text-cyan-200 font-mono text-[10px]">
                            {samples.length} Mẫu Thật
                        </span>
                    </button>
                </div>

                <div className="text-xs font-mono text-slate-400">
                    Đầu ra đo lường: <span className="text-amber-300">Thể tích (m³)</span> •{" "}
                    <span className="text-emerald-300">Khối lượng (tấn/kg)</span> •{" "}
                    <span className="text-cyan-300">Trọng lượng (kN)</span>
                </div>
            </div>

            {/* MODE 1: PRIMARY VIDEO INPUT WORKSPACE */}
            {inputMode === "video" && (
                <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
                    {/* Left 7 Cols: 1-Click Real Gate Videos */}
                    <div className="xl:col-span-7 bg-slate-900/90 border border-slate-800 rounded-xl p-4 flex flex-col justify-between">
                        <div>
                            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                                <div className="flex items-center gap-2">
                                    <Video className="w-4 h-4 text-cyan-400" />
                                    <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
                                        Video Thực Tế Xe Chở Vật Liệu Qua Cổng (1-Click Test)
                                    </h2>
                                </div>
                                <span className="text-[11px] font-mono text-emerald-300 bg-emerald-950/60 border border-emerald-800/60 px-2 py-0.5 rounded">
                                    100% Real Gate / Haul Road Videos
                                </span>
                            </div>

                            <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                                {videoSamples.map((vid) => {
                                    const isSelected =
                                        currentResult?.sample_id === vid.sample_id ||
                                        (!currentResult && selectedVideoSampleId === vid.sample_id);
                                    return (
                                        <button
                                            key={vid.sample_id}
                                            type="button"
                                            disabled={isInspecting}
                                            onClick={() => handleQuickVideoClick(vid)}
                                            className={`group text-left p-2 rounded-lg border transition flex flex-col justify-between overflow-hidden ${
                                                isSelected
                                                    ? "bg-cyan-950/60 border-cyan-500 ring-1 ring-cyan-500/50"
                                                    : "bg-slate-950/70 border-slate-800 hover:border-slate-700 hover:bg-slate-900"
                                            }`}
                                        >
                                            <div>
                                                <div className="relative mb-2 rounded-md overflow-hidden border border-slate-800 bg-black h-28">
                                                    <img
                                                        src={vid.thumbnail_url}
                                                        alt={vid.title}
                                                        className="w-full h-full object-cover group-hover:scale-105 transition duration-300"
                                                    />
                                                    <div className="absolute inset-0 bg-gradient-to-t from-slate-950/80 via-transparent to-transparent" />
                                                    <span className="absolute top-1.5 left-1.5 px-1.5 py-0.5 rounded bg-cyan-600/90 text-white text-[10px] font-mono font-bold flex items-center gap-1">
                                                        <Play className="w-2.5 h-2.5 fill-current" />
                                                        VIDEO
                                                    </span>
                                                    <span className="absolute bottom-1.5 right-1.5 px-1.5 py-0.5 rounded bg-slate-950/85 text-slate-200 text-[10px] font-mono">
                                                        {vid.duration_sec}s • {vid.fps}fps
                                                    </span>
                                                </div>
                                                <div className="text-xs font-mono font-bold text-cyan-300">
                                                    {vid.sample_id} • {vid.plate_number}
                                                </div>
                                                <p className="text-xs font-semibold text-slate-100 line-clamp-1 mt-0.5">
                                                    {vid.title}
                                                </p>
                                                <p className="text-[11px] text-slate-400 line-clamp-2 mt-0.5">
                                                    {vid.description}
                                                </p>
                                            </div>
                                            <div className="mt-2 pt-1.5 border-t border-slate-800/80 flex items-center justify-between text-[11px] font-mono text-amber-300">
                                                <span>{vid.axle_type}</span>
                                                <span className="truncate max-w-[130px]">
                                                    {vid.material_display_name}
                                                </span>
                                            </div>
                                        </button>
                                    );
                                })}
                            </div>
                        </div>

                        <div className="mt-3 pt-2.5 border-t border-slate-800/80 text-xs text-slate-400 flex flex-wrap justify-between gap-2">
                            <span>
                                Nhấn vào bất kỳ video nào để tự động tách nền, theo dõi xe qua cổng, dựng
                                đám mây điểm 3D và đo Thể tích / Khối lượng / Trọng lượng.
                            </span>
                        </div>
                    </div>

                    {/* Right 5 Cols: Drag-and-Drop Gate Video Uploader */}
                    <form
                        onSubmit={handleVideoUploadSubmit}
                        className="xl:col-span-5 bg-slate-900/90 border border-slate-800 rounded-xl p-4 flex flex-col justify-between space-y-3"
                    >
                        <div className="flex items-center justify-between">
                            <div className="flex items-center gap-2">
                                <Upload className="w-4 h-4 text-cyan-400" />
                                <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
                                    Tải Video Camera Cổng (.mp4 / .webm / .avi)
                                </h2>
                            </div>
                            <span className="text-[11px] font-mono text-cyan-400">
                                Auto 2D-to-3D Video
                            </span>
                        </div>

                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                            {/* Video File Input */}
                            <label className="flex flex-col items-center justify-center p-3.5 rounded-lg border-2 border-dashed border-cyan-700/70 hover:border-cyan-400 bg-cyan-950/20 cursor-pointer text-center transition">
                                <Film className="w-6 h-6 text-cyan-400 mb-1" />
                                <span className="text-xs font-bold text-slate-100">
                                    Chọn / Kéo Thả Video Xe Qua Cổng *
                                </span>
                                <span className="text-[11px] font-mono text-cyan-300 truncate max-w-full mt-1">
                                    {videoFile ? videoFile.name : ".mp4, .webm, .avi, .mov"}
                                </span>
                                <input
                                    type="file"
                                    accept="video/*,.mp4,.webm,.avi,.mov,.mkv"
                                    onChange={(e) => setVideoFile(e.target.files?.[0] ?? null)}
                                    className="hidden"
                                />
                            </label>

                            {/* Optional Overhead Cargo Camera Photo */}
                            <label className="flex flex-col items-center justify-center p-3.5 rounded-lg border border-dashed border-slate-700 hover:border-amber-500/70 bg-slate-950/60 cursor-pointer text-center transition">
                                <Layers className="w-6 h-6 text-amber-400 mb-1" />
                                <span className="text-xs font-semibold text-slate-200">
                                    Ảnh Camera Trên Cao (Tùy chọn)
                                </span>
                                <span className="text-[11px] font-mono text-slate-400 truncate max-w-full mt-1">
                                    {videoTopCargoFile
                                        ? videoTopCargoFile.name
                                        : "Tự động cắt vùng hàng từ video"}
                                </span>
                                <input
                                    type="file"
                                    accept="image/*"
                                    onChange={(e) =>
                                        setVideoTopCargoFile(e.target.files?.[0] ?? null)
                                    }
                                    className="hidden"
                                />
                            </label>
                        </div>

                        {/* Optional Parameters */}
                        <div className="grid grid-cols-3 gap-2">
                            <div>
                                <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                                    Biển Số Xe
                                </label>
                                <input
                                    type="text"
                                    placeholder="29H-482.19"
                                    value={plateNumberInput}
                                    onChange={(e) => setPlateNumberInput(e.target.value)}
                                    className="w-full px-2.5 py-1.5 rounded bg-slate-950 border border-slate-800 text-xs font-mono text-slate-200 focus:outline-none focus:border-cyan-500"
                                />
                            </div>
                            <div>
                                <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                                    Cấu Hình Trục
                                </label>
                                <select
                                    value={axleOverride}
                                    onChange={(e) => setAxleOverride(e.target.value)}
                                    className="w-full px-2 py-1.5 rounded bg-slate-950 border border-slate-800 text-xs font-mono text-slate-200 focus:outline-none focus:border-cyan-500"
                                >
                                    <option value="auto">Auto-Detect</option>
                                    <option value="2">2-Axle (16t)</option>
                                    <option value="3">3-Axle (24t)</option>
                                    <option value="4">4-Axle (30t)</option>
                                    <option value="5">5-Axle (44t)</option>
                                </select>
                            </div>
                            <div>
                                <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                                    Loại Vật Liệu
                                </label>
                                <select
                                    value={videoMaterialOverride}
                                    onChange={(e) => setVideoMaterialOverride(e.target.value)}
                                    className="w-full px-2 py-1.5 rounded bg-slate-950 border border-slate-800 text-xs font-mono text-slate-200 focus:outline-none focus:border-cyan-500"
                                >
                                    <option value="auto">AI Tự Nhận Diện</option>
                                    <option value="dry_yellow_sand">Cát vàng khô (1.45)</option>
                                    <option value="wet_sand">Cát ướt (1.85)</option>
                                    <option value="crushed_stone">Đá dăm 1x2 (1.60)</option>
                                    <option value="graded_gravel">Sỏi sông (1.55)</option>
                                    <option value="anthracite_coal">Than đá (0.85)</option>
                                </select>
                            </div>
                        </div>

                        <button
                            type="submit"
                            disabled={isInspecting}
                            className="w-full py-2.5 px-4 rounded-lg bg-gradient-to-r from-cyan-600 to-blue-600 hover:from-cyan-500 hover:to-blue-500 disabled:opacity-50 text-white font-bold text-xs uppercase tracking-wider flex items-center justify-center gap-2 shadow-lg shadow-cyan-950/50 transition"
                        >
                            <Play className="w-4 h-4 fill-current" />
                            {isInspecting
                                ? "Đang Phân Tích Video & Tái Tạo 3D Đa Khung Hình..."
                                : videoFile
                                  ? `Phân Tích Video "${videoFile.name}"`
                                  : `Chạy Phân Tích Video Mẫu (${selectedVideoSampleId})`}
                        </button>
                    </form>
                </div>
            )}

            {/* MODE 2: STATIC REAL PHOTO & KITTI 3D LIDAR BENCHMARK WORKSPACE */}
            {inputMode === "image_lidar" && (
                <div className="grid grid-cols-1 xl:grid-cols-12 gap-5">
                    <div className="xl:col-span-7 bg-slate-900/90 border border-slate-800 rounded-xl p-4 flex flex-col justify-between">
                        <div>
                            <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                                <div className="flex items-center gap-2">
                                    <Sparkles className="w-4 h-4 text-cyan-400" />
                                    <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
                                        Ảnh Chụp Xe Tải Thật & KITTI 3D LiDAR Benchmark
                                    </h2>
                                </div>
                                <label className="flex items-center gap-2 text-xs text-amber-300 bg-amber-950/50 border border-amber-700/50 px-2.5 py-1 rounded-lg cursor-pointer">
                                    <input
                                        type="checkbox"
                                        checked={forceMonocularDepth}
                                        onChange={(e) => setForceMonocularDepth(e.target.checked)}
                                        className="rounded border-amber-600 text-amber-500 focus:ring-0"
                                    />
                                    <span>Chế độ chỉ dùng ảnh 2D (Depth-Anything-V2)</span>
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
                                            className={`group text-left p-2 rounded-lg border transition flex flex-col justify-between overflow-hidden ${
                                                isSelected
                                                    ? "bg-cyan-950/60 border-cyan-500/80 ring-1 ring-cyan-500/50"
                                                    : "bg-slate-950/70 border-slate-800 hover:border-slate-700 hover:bg-slate-900"
                                            }`}
                                        >
                                            <div>
                                                {sample.image_url && (
                                                    <div className="relative mb-2 rounded-md overflow-hidden border border-slate-800 bg-slate-900 h-24">
                                                        <img
                                                            src={sample.image_url}
                                                            alt={sample.title}
                                                            className="w-full h-full object-cover group-hover:scale-105 transition duration-300"
                                                        />
                                                        <span
                                                            className={`absolute top-1.5 right-1.5 text-[10px] font-mono px-1.5 py-0.5 rounded font-semibold backdrop-blur-sm ${
                                                                samplePass
                                                                    ? "bg-emerald-950/90 text-emerald-300 border border-emerald-700/70"
                                                                    : "bg-rose-950/90 text-rose-300 border border-rose-700/70"
                                                            }`}
                                                        >
                                                            {samplePass ? "LEGAL" : "OVERLOAD"}
                                                        </span>
                                                        {sample.sample_id.startsWith("KITTI") && (
                                                            <span className="absolute bottom-1.5 left-1.5 text-[9px] font-mono px-1.5 py-0.5 rounded bg-cyan-950/90 text-cyan-200 border border-cyan-700/70">
                                                                REAL KITTI LIDAR
                                                            </span>
                                                        )}
                                                    </div>
                                                )}
                                                <div className="text-xs font-mono font-bold text-cyan-300 truncate">
                                                    {sample.sample_id} • {sample.plate_number}
                                                </div>
                                                <p className="text-xs font-medium text-slate-200 line-clamp-1">
                                                    {sample.material_display_name}
                                                </p>
                                            </div>
                                            <div className="mt-1.5 pt-1.5 border-t border-slate-800/80 flex items-center justify-between text-[11px] font-mono text-slate-400">
                                                <span>{sample.axle_type}</span>
                                                <span>V:{sample.gt_cargo_volume_m3.toFixed(1)}m³</span>
                                                <span>GVW:{sample.gt_gross_weight_tons.toFixed(1)}t</span>
                                            </div>
                                        </button>
                                    );
                                })}
                            </div>
                        </div>
                    </div>

                    {/* Right 5 Cols: Custom Static Image + Optional LiDAR Upload */}
                    <form
                        onSubmit={handleCustomImageUploadSubmit}
                        className="xl:col-span-5 bg-slate-900/90 border border-slate-800 rounded-xl p-4 flex flex-col justify-between space-y-3"
                    >
                        <div className="flex items-center justify-between">
                            <div className="flex items-center gap-2">
                                <Upload className="w-4 h-4 text-cyan-400" />
                                <h2 className="text-sm font-semibold uppercase tracking-wider text-slate-200">
                                    Tải Ảnh Xe Tải / File LiDAR 3D
                                </h2>
                            </div>
                            <span className="text-[11px] font-mono text-slate-400">
                                .jpg/.png + .bin/.ply
                            </span>
                        </div>

                        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5">
                            <label className="flex flex-col items-center justify-center p-2.5 rounded-lg border border-dashed border-slate-700 hover:border-cyan-500/70 bg-slate-950/60 cursor-pointer text-center transition">
                                <ImageIcon className="w-5 h-5 text-cyan-400 mb-1" />
                                <span className="text-xs font-medium text-slate-200">
                                    Ảnh Xe Ngang *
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

                            <label className="flex flex-col items-center justify-center p-2.5 rounded-lg border border-dashed border-slate-700 hover:border-amber-500/70 bg-slate-950/60 cursor-pointer text-center transition">
                                <Layers className="w-5 h-5 text-amber-400 mb-1" />
                                <span className="text-xs font-medium text-slate-200">
                                    Ảnh Bề Mặt Hàng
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

                        <div className="grid grid-cols-3 gap-2">
                            <div>
                                <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                                    Biển Số Xe
                                </label>
                                <input
                                    type="text"
                                    placeholder="29H-482.19"
                                    value={plateNumberInput}
                                    onChange={(e) => setPlateNumberInput(e.target.value)}
                                    className="w-full px-2.5 py-1.5 rounded bg-slate-950 border border-slate-800 text-xs font-mono text-slate-200 focus:outline-none focus:border-cyan-500"
                                />
                            </div>
                            <div>
                                <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                                    Cấu Hình Trục
                                </label>
                                <select
                                    value={axleOverride}
                                    onChange={(e) => setAxleOverride(e.target.value)}
                                    className="w-full px-2 py-1.5 rounded bg-slate-950 border border-slate-800 text-xs font-mono text-slate-200 focus:outline-none focus:border-cyan-500"
                                >
                                    <option value="auto">Auto-Detect</option>
                                    <option value="2">2-Axle (16.0t)</option>
                                    <option value="3">3-Axle (24.0t)</option>
                                    <option value="4">4-Axle (30.0t)</option>
                                    <option value="5">5-Axle (44.0t)</option>
                                </select>
                            </div>
                            <div>
                                <label className="block text-[10px] font-mono uppercase text-slate-400 mb-1">
                                    Chiều Cao Sàn (m)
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
                                ? "Đang Chạy Pipeline 2D-to-3D..."
                                : sideImageFile
                                  ? "Đo Thể Tích & Khối Lượng Ảnh Đã Tải"
                                  : `Chạy Kiểm Tra Mẫu (${selectedSampleId})`}
                        </button>
                    </form>
                </div>
            )}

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
                                <div className="flex flex-wrap items-center gap-2.5">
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
                                    <span className="text-xs font-mono px-2 py-0.5 rounded bg-cyan-950 text-cyan-300 border border-cyan-800">
                                        {currentResult.input_mode === "video"
                                            ? "VIDEO GATE STREAM"
                                            : "IMAGE / LIDAR"}
                                    </span>
                                </div>
                                <p className="text-xs text-slate-300 mt-0.5 font-mono">
                                    ID: {currentResult.inspection_id} • Biển số:{" "}
                                    <strong className="text-white">{currentResult.plate_number}</strong> •
                                    Cấu hình: {currentResult.weight.axle_type.toUpperCase()} • Xử lý:{" "}
                                    {currentResult.processing_time_ms.toFixed(0)} ms
                                </p>
                            </div>
                        </div>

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

                    {/* 5 Core Metrology Cards: Dimensions | Volume (m³) | Material (ρ) | Mass (t/kg) | Weight Force (kN) */}
                    <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-5 gap-3.5">
                        {/* Card 1: Dimensions */}
                        <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-3.5">
                            <div className="flex items-center justify-between text-[11px] text-slate-400 mb-1.5">
                                <span className="font-semibold uppercase tracking-wider">
                                    1. Kích Thước Xe (OBB)
                                </span>
                                <Ruler className="w-4 h-4 text-cyan-400" />
                            </div>
                            <div className="text-xl font-mono font-bold text-white">
                                {currentResult.dimensions.length_m.toFixed(2)}×
                                {currentResult.dimensions.width_m.toFixed(2)}×
                                {currentResult.dimensions.height_m.toFixed(2)}
                                <span className="text-xs font-normal text-slate-400"> m</span>
                            </div>
                            <div className="mt-2 pt-2 border-t border-slate-800/80 text-[11px] font-mono text-slate-400 space-y-0.5">
                                <div>
                                    Thùng: {currentResult.dimensions.bed_length_m}×
                                    {currentResult.dimensions.bed_width_m}m
                                </div>
                                <div>
                                    Giới hạn H ≤ {currentResult.dimensions.max_legal_height_m}m
                                </div>
                            </div>
                        </div>

                        {/* Card 2: Net Cargo Volume (m³) */}
                        <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-3.5">
                            <div className="flex items-center justify-between text-[11px] text-slate-400 mb-1.5">
                                <span className="font-semibold uppercase tracking-wider">
                                    2. Thể Tích Hàng (V_net)
                                </span>
                                <Box className="w-4 h-4 text-amber-400" />
                            </div>
                            <div className="flex items-baseline gap-1.5">
                                <span className="text-2xl font-mono font-bold text-amber-300">
                                    {currentResult.cargo_volume.net_volume_m3.toFixed(2)}
                                </span>
                                <span className="text-xs font-mono text-slate-300">m³</span>
                                {currentResult.video_telemetry && (
                                    <span className="text-[10px] font-mono text-cyan-300 ml-auto">
                                        ±{currentResult.video_telemetry.volume_std_m3.toFixed(2)} m³
                                    </span>
                                )}
                            </div>
                            <div className="mt-2 pt-2 border-t border-slate-800/80 text-[11px] font-mono text-slate-400 space-y-0.5">
                                <div>
                                    Độ dày TB Δh: {currentResult.cargo_volume.mean_cargo_depth_m.toFixed(2)}m
                                </div>
                                <div>
                                    Lưới DEM: {currentResult.cargo_volume.grid_resolution_m}m ×{" "}
                                    {currentResult.cargo_volume.grid_resolution_m}m
                                </div>
                            </div>
                        </div>

                        {/* Card 3: Material & Bulk Density */}
                        <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-3.5">
                            <div className="flex items-center justify-between text-[11px] text-slate-400 mb-1.5">
                                <span className="font-semibold uppercase tracking-wider">
                                    3. Vật Liệu & Tỷ Trọng (ρ)
                                </span>
                                <Cpu className="w-4 h-4 text-purple-400" />
                            </div>
                            <div className="text-base font-bold text-white truncate">
                                {currentResult.material.display_name}
                            </div>
                            <div className="mt-2 pt-2 border-t border-slate-800/80 text-[11px] font-mono text-slate-300 space-y-0.5">
                                <div>
                                    ρ_hat: {currentResult.material.probability_weighted_density_t_m3.toFixed(2)}{" "}
                                    t/m³ (×{currentResult.material.compaction_factor})
                                </div>
                                <div className="text-purple-300">
                                    ρ_hiệu dụng: {currentResult.material.effective_density_t_m3.toFixed(2)} t/m³
                                </div>
                            </div>
                        </div>

                        {/* Card 4: Mass (Khối Lượng - Metric Tons & kg) */}
                        <div className="bg-slate-900/90 border border-slate-800 rounded-xl p-3.5">
                            <div className="flex items-center justify-between text-[11px] text-slate-400 mb-1.5">
                                <span className="font-semibold uppercase tracking-wider">
                                    4. Khối Lượng (Mass)
                                </span>
                                <Scale className="w-4 h-4 text-emerald-400" />
                            </div>
                            <div className="flex items-baseline gap-1.5">
                                <span className="text-2xl font-mono font-bold text-emerald-300">
                                    {currentResult.weight.net_payload_tons.toFixed(2)}
                                </span>
                                <span className="text-xs font-mono text-slate-300">tấn hàng</span>
                            </div>
                            <div className="mt-2 pt-2 border-t border-slate-800/80 text-[11px] font-mono text-slate-300 space-y-0.5">
                                <div>
                                    M_net: {currentResult.weight.net_payload_kg.toLocaleString()} kg
                                </div>
                                <div
                                    className={
                                        currentResult.weight.overload_tons > 0
                                            ? "text-rose-400 font-bold"
                                            : "text-slate-300"
                                    }
                                >
                                    Tổng GVW: {currentResult.weight.gross_vehicle_weight_tons.toFixed(2)}t /{" "}
                                    {currentResult.weight.legal_gvw_limit_tons.toFixed(0)}t
                                </div>
                            </div>
                        </div>

                        {/* Card 5: Gravitational Weight Force (Trọng Lượng - kN) & Axle Load */}
                        <div className="bg-slate-900/90 border border-cyan-900/70 rounded-xl p-3.5">
                            <div className="flex items-center justify-between text-[11px] text-cyan-300 mb-1.5">
                                <span className="font-semibold uppercase tracking-wider">
                                    5. Trọng Lượng (P = M·g)
                                </span>
                                <Weight className="w-4 h-4 text-cyan-400" />
                            </div>
                            <div className="flex items-baseline gap-1.5">
                                <span className="text-2xl font-mono font-bold text-cyan-300">
                                    {currentResult.weight.gross_weight_force_kn.toFixed(1)}
                                </span>
                                <span className="text-xs font-mono text-slate-300">kN (Tổng)</span>
                            </div>
                            <div className="mt-2 pt-2 border-t border-slate-800/80 text-[11px] font-mono text-slate-300 space-y-0.5">
                                <div>
                                    P_hàng: {currentResult.weight.net_weight_force_kn.toFixed(1)} kN (g=9.81)
                                </div>
                                <div className="text-amber-300">
                                    Tải trục TB: {currentResult.weight.mean_axle_load_tons.toFixed(2)}t (
                                    {currentResult.weight.mean_axle_load_kn.toFixed(1)} kN/trục)
                                </div>
                            </div>
                        </div>
                    </div>

                    {/* Video Gate Crossing Panel (Shown whenever input_mode === 'video') */}
                    {currentResult.video_telemetry && (
                        <VideoGateAnalysisPanel telemetry={currentResult.video_telemetry} />
                    )}

                    {/* Visual Results Split-View: Left 2D Segmentation Overlay | Right Interactive 3D Point Cloud & DEM */}
                    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                        <div className="lg:col-span-6 bg-slate-900/90 border border-slate-800 rounded-xl overflow-hidden flex flex-col">
                            <div className="flex items-center justify-between px-4 py-2.5 bg-slate-900 border-b border-slate-800">
                                <div className="flex items-center gap-2">
                                    <Truck className="w-4 h-4 text-cyan-400" />
                                    <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                                        {currentResult.input_mode === "video"
                                            ? "Best Gate Keyframe — 2D Segmentation Overlay"
                                            : "2D Segmentation Mask Overlay (Cabin • Bed • Axles • Cargo ROI)"}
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

                            <div className="p-3.5 border-t border-slate-800 grid grid-cols-1 sm:grid-cols-12 gap-3.5 items-center bg-slate-900/60">
                                <div className="sm:col-span-4 flex flex-col items-center">
                                    <div className="text-[10px] font-mono uppercase text-slate-400 mb-1">
                                        Vùng Bề Mặt Vật Liệu (ROI)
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
                                            Xác Suất Phân Loại Vật Liệu Rời
                                        </span>
                                        <span className="font-mono text-cyan-300">
                                            {currentResult.material.erp_material_code}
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

                    {/* 3 Compliance Rules Breakdown + Expandable SAP/ERP GRN JSON */}
                    <div className="grid grid-cols-1 lg:grid-cols-12 gap-5">
                        <div className="lg:col-span-6 bg-slate-900/90 border border-slate-800 rounded-xl p-4 space-y-3">
                            <div className="flex items-center justify-between">
                                <div className="flex items-center gap-2">
                                    <Gauge className="w-4 h-4 text-cyan-400" />
                                    <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                                        Kiểm Định An Toàn & Quá Tải Qua Cổng (3 Quy Tắc)
                                    </h3>
                                </div>
                                <span className="text-xs font-mono text-slate-400">
                                    {currentResult.compliance.rules.filter((r) => r.passed).length}/3 Đạt Chuẩn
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
                                            <div>Đo được: {rule.measured_value}</div>
                                            <div>Giới hạn: {rule.threshold_value}</div>
                                        </div>
                                        <p className="mt-1.5 text-xs text-slate-400">{rule.detail}</p>
                                    </div>
                                ))}
                            </div>
                        </div>

                        <div className="lg:col-span-6 bg-slate-900/90 border border-slate-800 rounded-xl overflow-hidden flex flex-col">
                            <div className="flex items-center justify-between px-4 py-3 bg-slate-900 border-b border-slate-800">
                                <button
                                    type="button"
                                    onClick={() => setIsErpJsonOpen((prev) => !prev)}
                                    className="flex items-center gap-2 text-left"
                                >
                                    <FileCode2 className="w-4 h-4 text-cyan-400" />
                                    <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                                        SAP / ERP Goods Receipt Note (GRN) JSON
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
                                <pre className="p-4 text-xs font-mono text-cyan-200 bg-slate-950/90 overflow-x-auto max-h-[320px] leading-relaxed">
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
