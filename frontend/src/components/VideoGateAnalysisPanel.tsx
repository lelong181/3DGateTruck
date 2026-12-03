import React, { useState } from "react";
import { Activity, Clock, Film, Gauge, Sparkles, Video } from "lucide-react";
import { VideoInspectionTelemetry } from "../types/inspection";

interface VideoGateAnalysisPanelProps {
    telemetry: VideoInspectionTelemetry;
}

export const VideoGateAnalysisPanel: React.FC<VideoGateAnalysisPanelProps> = ({ telemetry }) => {
    const [showAnnotatedVideo, setShowAnnotatedVideo] = useState<boolean>(
        Boolean(telemetry.annotated_video_url)
    );
    const [selectedFrameIdx, setSelectedFrameIdx] = useState<number>(telemetry.best_frame_index);

    const activeVideoUrl =
        showAnnotatedVideo && telemetry.annotated_video_url
            ? telemetry.annotated_video_url
            : telemetry.source_video_url;

    const activeFrame =
        telemetry.tracked_frames.find((f) => f.frame_index === selectedFrameIdx) ??
        telemetry.tracked_frames.find((f) => f.is_best_keyframe) ??
        telemetry.tracked_frames[0];

    return (
        <div className="bg-slate-900/90 border border-cyan-800/60 rounded-xl overflow-hidden">
            {/* Header */}
            <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 bg-gradient-to-r from-cyan-950/70 to-slate-900 border-b border-slate-800">
                <div className="flex items-center gap-2">
                    <Film className="w-4 h-4 text-cyan-400" />
                    <span className="text-xs font-bold uppercase tracking-wider text-cyan-200">
                        Video Gate Crossing Tracking & Multi-Frame Temporal Stabilization
                    </span>
                    <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-slate-950 text-cyan-300 border border-cyan-800/60">
                        {telemetry.video_filename} ({telemetry.frame_width}×{telemetry.frame_height} @{" "}
                        {telemetry.fps} FPS • {telemetry.duration_sec}s)
                    </span>
                </div>

                <div className="flex items-center gap-1.5">
                    {telemetry.annotated_video_url && (
                        <button
                            type="button"
                            onClick={() => setShowAnnotatedVideo(true)}
                            className={`px-2.5 py-1 rounded text-xs font-medium transition ${
                                showAnnotatedVideo
                                    ? "bg-cyan-600 text-white"
                                    : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                            }`}
                        >
                            Annotated AI HUD Video
                        </button>
                    )}
                    {telemetry.source_video_url && (
                        <button
                            type="button"
                            onClick={() => setShowAnnotatedVideo(false)}
                            className={`px-2.5 py-1 rounded text-xs font-medium transition ${
                                !showAnnotatedVideo
                                    ? "bg-cyan-600 text-white"
                                    : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                            }`}
                        >
                            Original Gate Camera Video
                        </button>
                    )}
                </div>
            </div>

            {/* Body: Video Player + Multi-Frame Keyframe Telemetry */}
            <div className="p-4 grid grid-cols-1 lg:grid-cols-12 gap-4">
                {/* Left 5 Cols: Playable Gate Video */}
                <div className="lg:col-span-5 flex flex-col gap-2.5">
                    <div className="rounded-lg overflow-hidden border border-slate-800 bg-black flex items-center justify-center min-h-[260px]">
                        {activeVideoUrl ? (
                            <video
                                key={activeVideoUrl}
                                src={activeVideoUrl}
                                controls
                                autoPlay
                                loop
                                muted
                                playsInline
                                className="w-full max-h-[320px] object-contain"
                            />
                        ) : (
                            <div className="text-xs text-slate-400 font-mono p-6">
                                Video stream ready
                            </div>
                        )}
                    </div>

                    {/* Video Stream Telemetry Strip */}
                    <div className="grid grid-cols-3 gap-2 text-center font-mono text-xs">
                        <div className="p-2 rounded-lg bg-slate-950 border border-slate-800">
                            <div className="text-[10px] text-slate-400 flex items-center justify-center gap-1">
                                <Gauge className="w-3 h-3 text-cyan-400" />
                                Gate Speed
                            </div>
                            <div className="font-bold text-cyan-300 mt-0.5">
                                {telemetry.estimated_speed_kmh.toFixed(1)} km/h
                            </div>
                        </div>
                        <div className="p-2 rounded-lg bg-slate-950 border border-slate-800">
                            <div className="text-[10px] text-slate-400 flex items-center justify-center gap-1">
                                <Clock className="w-3 h-3 text-amber-400" />
                                Best Keyframe
                            </div>
                            <div className="font-bold text-amber-300 mt-0.5">
                                t={telemetry.best_timestamp_sec}s (#{telemetry.best_frame_index})
                            </div>
                        </div>
                        <div className="p-2 rounded-lg bg-slate-950 border border-slate-800">
                            <div className="text-[10px] text-slate-400 flex items-center justify-center gap-1">
                                <Activity className="w-3 h-3 text-emerald-400" />
                                Multi-Frame ±σ
                            </div>
                            <div className="font-bold text-emerald-300 mt-0.5">
                                ±{telemetry.volume_std_m3.toFixed(2)} m³ / ±
                                {telemetry.mass_std_tons.toFixed(2)}t
                            </div>
                        </div>
                    </div>
                </div>

                {/* Right 7 Cols: Tracked Gate-Crossing Keyframes Timeline */}
                <div className="lg:col-span-7 flex flex-col justify-between gap-3">
                    <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2 text-xs font-semibold text-slate-200">
                            <Sparkles className="w-4 h-4 text-amber-400" />
                            <span>
                                Multi-Frame Temporal Stabilization ({telemetry.tracked_frames.length}{" "}
                                tracked crossing frames from {telemetry.frames_analyzed} scanned)
                            </span>
                        </div>
                        {activeFrame && (
                            <span className="text-[11px] font-mono text-cyan-300">
                                Frame #{activeFrame.frame_index}: V={activeFrame.est_volume_m3}m³ •
                                M_net={activeFrame.est_net_mass_tons}t • P={activeFrame.est_gross_weight_kn}kN
                            </span>
                        )}
                    </div>

                    <div className="grid grid-cols-2 sm:grid-cols-3 gap-2.5">
                        {telemetry.tracked_frames.map((frame) => {
                            const isSelected = frame.frame_index === selectedFrameIdx;
                            return (
                                <button
                                    key={frame.frame_index}
                                    type="button"
                                    onClick={() => setSelectedFrameIdx(frame.frame_index)}
                                    className={`text-left rounded-lg overflow-hidden border transition ${
                                        frame.is_best_keyframe
                                            ? "border-amber-400/90 bg-amber-950/30 ring-1 ring-amber-400/50"
                                            : isSelected
                                              ? "border-cyan-500 bg-cyan-950/40"
                                              : "border-slate-800 bg-slate-950/70 hover:border-slate-700"
                                    }`}
                                >
                                    <div className="relative h-24 bg-black">
                                        <img
                                            src={frame.thumbnail_base64}
                                            alt={`Frame ${frame.frame_index}`}
                                            className="w-full h-full object-cover"
                                        />
                                        <span className="absolute top-1 left-1 px-1.5 py-0.5 rounded bg-slate-950/85 text-[10px] font-mono text-cyan-300">
                                            t={frame.timestamp_sec}s
                                        </span>
                                        {frame.is_best_keyframe && (
                                            <span className="absolute top-1 right-1 px-1.5 py-0.5 rounded bg-amber-500 text-slate-950 text-[9px] font-mono font-bold">
                                                BEST GATE
                                            </span>
                                        )}
                                    </div>
                                    <div className="p-2 text-[10px] font-mono space-y-0.5">
                                        <div className="flex justify-between text-slate-200">
                                            <span>Vol: {frame.est_volume_m3.toFixed(2)} m³</span>
                                            <span className="text-emerald-300">
                                                Net: {frame.est_net_mass_tons.toFixed(2)}t
                                            </span>
                                        </div>
                                        <div className="flex justify-between text-slate-400">
                                            <span>GVW: {frame.est_gross_mass_tons.toFixed(1)}t</span>
                                            <span className="text-amber-300">
                                                {frame.est_gross_weight_kn.toFixed(0)} kN
                                            </span>
                                        </div>
                                    </div>
                                </button>
                            );
                        })}
                    </div>

                    <div className="text-[11px] font-mono text-slate-400 bg-slate-950/80 border border-slate-800 rounded-lg px-3 py-2 flex items-center gap-2">
                        <Video className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
                        <span>
                            Pipeline tự động tách nền động (Temporal Median Background Subtraction), bám
                            theo xe qua vạch Laser cổng, chọn Keyframe sắc nét nhất và lấy trung vị đa
                            khung hình để ổn định thể tích (m³), khối lượng (tấn/kg) và trọng lượng (kN).
                        </span>
                    </div>
                </div>
            </div>
        </div>
    );
};
