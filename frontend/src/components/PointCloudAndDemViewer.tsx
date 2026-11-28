import React, { useEffect, useRef, useState } from "react";
import { Box, Layers, Map, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import {
    CargoVolume,
    DemHeatmapData,
    Point3DItem,
    VehicleDimensions
} from "../types/inspection";

interface PointCloudAndDemViewerProps {
    points: Point3DItem[];
    demHeatmap: DemHeatmapData;
    dimensions: VehicleDimensions;
    cargoVolume: CargoVolume;
    depthSource: string;
}

type ViewerMode = "point_cloud_3d" | "dem_surface_3d" | "dem_heatmap_2d";

function mapElevationToThermalRgb(normalizedValue: number): [number, number, number] {
    const clamped = Math.max(0, Math.min(1, normalizedValue));
    if (clamped < 0.25) {
        const t = clamped / 0.25;
        return [
            Math.round(30 + 15 * t),
            Math.round(64 + 130 * t),
            Math.round(175 + 65 * t)
        ];
    }
    if (clamped < 0.55) {
        const t = (clamped - 0.25) / 0.30;
        return [
            Math.round(45 + 185 * t),
            Math.round(194 + 35 * t),
            Math.round(240 - 180 * t)
        ];
    }
    if (clamped < 0.80) {
        const t = (clamped - 0.55) / 0.25;
        return [
            Math.round(230 + 22 * t),
            Math.round(229 - 95 * t),
            Math.round(60 - 40 * t)
        ];
    }
    const t = (clamped - 0.80) / 0.20;
    return [
        252,
        Math.round(134 - 95 * t),
        Math.round(20 + 25 * t)
    ];
}

export const PointCloudAndDemViewer: React.FC<PointCloudAndDemViewerProps> = ({
    points,
    demHeatmap,
    dimensions,
    cargoVolume,
    depthSource
}) => {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const [mode, setMode] = useState<ViewerMode>("point_cloud_3d");
    const [yawRad, setYawRad] = useState<number>(-0.68);
    const [pitchRad, setPitchRad] = useState<number>(0.48);
    const [zoomScale, setZoomScale] = useState<number>(1.0);
    const [showObbBox, setShowObbBox] = useState<boolean>(true);
    const [hoverInfo, setHoverInfo] = useState<string | null>(null);

    const isDraggingRef = useRef<boolean>(false);
    const lastMouseRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });

    const handleMouseDown = (event: React.MouseEvent<HTMLCanvasElement>) => {
        if (mode === "dem_heatmap_2d") {
            return;
        }
        isDraggingRef.current = true;
        lastMouseRef.current = { x: event.clientX, y: event.clientY };
    };

    const handleMouseMove = (event: React.MouseEvent<HTMLCanvasElement>) => {
        const canvas = canvasRef.current;
        if (!canvas) {
            return;
        }

        if (mode === "dem_heatmap_2d") {
            const rect = canvas.getBoundingClientRect();
            const relX = event.clientX - rect.left;
            const relY = event.clientY - rect.top;
            const padLeft = 56;
            const padRight = 84;
            const padTop = 38;
            const padBottom = 46;
            const plotW = Math.max(10, rect.width - padLeft - padRight);
            const plotH = Math.max(10, rect.height - padTop - padBottom);

            const rows = demHeatmap.grid_z.length;
            const cols = rows > 0 ? demHeatmap.grid_z[0].length : 0;
            if (
                rows > 0 &&
                cols > 0 &&
                relX >= padLeft &&
                relX <= padLeft + plotW &&
                relY >= padTop &&
                relY <= padTop + plotH
            ) {
                const colIdx = Math.min(
                    cols - 1,
                    Math.max(0, Math.floor(((relX - padLeft) / plotW) * cols))
                );
                const rowIdx = Math.min(
                    rows - 1,
                    Math.max(0, Math.floor(((relY - padTop) / plotH) * rows))
                );
                const zVal = demHeatmap.grid_z[rowIdx][colIdx];
                const netDepth = Math.max(0, zVal - demHeatmap.bed_floor_z);
                const xCoord = demHeatmap.x_coords[colIdx] ?? 0;
                const yCoord = demHeatmap.y_coords[rowIdx] ?? 0;
                setHoverInfo(
                    `X: ${xCoord.toFixed(2)}m | Y: ${yCoord.toFixed(2)}m | Z_surf: ${zVal.toFixed(2)}m | Net Fill Δh: ${netDepth.toFixed(2)}m`
                );
            } else {
                setHoverInfo(null);
            }
            return;
        }

        if (!isDraggingRef.current) {
            return;
        }
        const deltaX = event.clientX - lastMouseRef.current.x;
        const deltaY = event.clientY - lastMouseRef.current.y;
        lastMouseRef.current = { x: event.clientX, y: event.clientY };

        setYawRad((prev) => prev + deltaX * 0.0085);
        setPitchRad((prev) => Math.max(0.08, Math.min(1.45, prev + deltaY * 0.0075)));
    };

    const handleMouseUp = () => {
        isDraggingRef.current = false;
    };

    const handleWheel = (event: React.WheelEvent<HTMLCanvasElement>) => {
        event.preventDefault();
        const factor = event.deltaY < 0 ? 1.1 : 0.91;
        setZoomScale((prev) => Math.max(0.55, Math.min(2.6, prev * factor)));
    };

    const resetCamera = () => {
        setYawRad(-0.68);
        setPitchRad(0.48);
        setZoomScale(1.0);
    };

    useEffect(() => {
        const canvas = canvasRef.current;
        if (!canvas) {
            return;
        }
        const ctx = canvas.getContext("2d");
        if (!ctx) {
            return;
        }

        const dpr = window.devicePixelRatio || 1;
        const width = canvas.clientWidth || 640;
        const height = canvas.clientHeight || 420;
        canvas.width = width * dpr;
        canvas.height = height * dpr;
        ctx.scale(dpr, dpr);

        // Background gradient
        const bgGrad = ctx.createLinearGradient(0, 0, 0, height);
        bgGrad.addColorStop(0, "#090d16");
        bgGrad.addColorStop(1, "#0f172a");
        ctx.fillStyle = bgGrad;
        ctx.fillRect(0, 0, width, height);

        if (mode === "dem_heatmap_2d") {
            const padLeft = 56;
            const padRight = 84;
            const padTop = 38;
            const padBottom = 46;
            const plotW = Math.max(40, width - padLeft - padRight);
            const plotH = Math.max(40, height - padTop - padBottom);

            const grid = demHeatmap.grid_z;
            const rows = grid.length;
            const cols = rows > 0 ? grid[0].length : 0;
            const zMin = demHeatmap.bed_floor_z;
            const zMax = Math.max(demHeatmap.max_z, zMin + 0.25);

            if (rows > 0 && cols > 0) {
                const cellW = plotW / cols;
                const cellH = plotH / rows;

                for (let r = 0; r < rows; r += 1) {
                    for (let c = 0; c < cols; c += 1) {
                        const zVal = grid[r][c];
                        const norm = (zVal - zMin) / Math.max(zMax - zMin, 0.05);
                        const [red, green, blue] = mapElevationToThermalRgb(norm);
                        ctx.fillStyle = `rgb(${red}, ${green}, ${blue})`;
                        ctx.fillRect(
                            padLeft + c * cellW,
                            padTop + r * cellH,
                            Math.ceil(cellW),
                            Math.ceil(cellH)
                        );
                    }
                }

                // Subtle grid lines
                ctx.strokeStyle = "rgba(15, 23, 42, 0.22)";
                ctx.lineWidth = 0.5;
                for (let r = 0; r <= rows; r += 2) {
                    const y = padTop + r * cellH;
                    ctx.beginPath();
                    ctx.moveTo(padLeft, y);
                    ctx.lineTo(padLeft + plotW, y);
                    ctx.stroke();
                }
                for (let c = 0; c <= cols; c += 3) {
                    const x = padLeft + c * cellW;
                    ctx.beginPath();
                    ctx.moveTo(x, padTop);
                    ctx.lineTo(x, padTop + plotH);
                    ctx.stroke();
                }
            }

            // Border around DEM truck bed
            ctx.strokeStyle = "#38bdf8";
            ctx.lineWidth = 2;
            ctx.strokeRect(padLeft, padTop, plotW, plotH);

            // Title & axes labels
            ctx.fillStyle = "#e2e8f0";
            ctx.font = "600 12px Inter, sans-serif";
            ctx.fillText(
                `2.5D Digital Elevation Model (DEM) Grid (${cargoVolume.grid_resolution_m}m × ${cargoVolume.grid_resolution_m}m) — Interior Truck Bed`,
                padLeft,
                22
            );

            ctx.fillStyle = "#94a3b8";
            ctx.font = "11px JetBrains Mono, monospace";
            ctx.fillText(
                `Longitudinal Bed Axis X (${dimensions.bed_length_m.toFixed(2)}m)`,
                padLeft + plotW * 0.3,
                height - 14
            );

            ctx.save();
            ctx.translate(18, padTop + plotH * 0.72);
            ctx.rotate(-Math.PI / 2);
            ctx.fillText(`Lateral Width Y (${dimensions.bed_width_m.toFixed(2)}m)`, 0, 0);
            ctx.restore();

            // Thermal Elevation Colorbar on the right
            const barX = padLeft + plotW + 18;
            const barW = 16;
            for (let i = 0; i < plotH; i += 1) {
                const norm = 1.0 - i / plotH;
                const [r, g, b] = mapElevationToThermalRgb(norm);
                ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
                ctx.fillRect(barX, padTop + i, barW, 2);
            }
            ctx.strokeStyle = "#475569";
            ctx.lineWidth = 1;
            ctx.strokeRect(barX, padTop, barW, plotH);

            ctx.fillStyle = "#e2e8f0";
            ctx.font = "10px JetBrains Mono, monospace";
            ctx.fillText(`${zMax.toFixed(2)}m`, barX + barW + 6, padTop + 10);
            ctx.fillText(
                `${((zMax + zMin) * 0.5).toFixed(2)}m`,
                barX + barW + 6,
                padTop + plotH * 0.5 + 4
            );
            ctx.fillText(`${zMin.toFixed(2)}m`, barX + barW + 6, padTop + plotH);
            return;
        }

        // 3D Perspective Orbit Projection Engine
        const centerX = width * 0.5;
        const centerY = height * 0.58;
        const baseScale = (Math.min(width, height) / Math.max(dimensions.length_m * 1.18, 9.5)) * zoomScale;

        const cosYaw = Math.cos(yawRad);
        const sinYaw = Math.sin(yawRad);
        const cosPitch = Math.cos(pitchRad);
        const sinPitch = Math.sin(pitchRad);

        const zCenterOffset = dimensions.height_m * 0.42;

        const project3D = (x: number, y: number, z: number) => {
            const zShifted = z - zCenterOffset;
            const rx = x * cosYaw - y * sinYaw;
            const ry = x * sinYaw + y * cosYaw;
            const screenX = centerX + rx * baseScale;
            const screenY = centerY + (ry * sinPitch - zShifted * cosPitch) * baseScale;
            const depthKey = ry * cosPitch + zShifted * sinPitch;
            return { screenX, screenY, depthKey };
        };

        // 1. Draw Ground Reference Grid at Z = 0
        ctx.strokeStyle = "rgba(51, 65, 85, 0.45)";
        ctx.lineWidth = 1;
        const gridHalfL = Math.ceil(dimensions.length_m * 0.65);
        const gridHalfW = Math.ceil(dimensions.width_m * 0.85);
        for (let gx = -gridHalfL; gx <= gridHalfL; gx += 1) {
            const p1 = project3D(gx, -gridHalfW, 0);
            const p2 = project3D(gx, gridHalfW, 0);
            ctx.beginPath();
            ctx.moveTo(p1.screenX, p1.screenY);
            ctx.lineTo(p2.screenX, p2.screenY);
            ctx.stroke();
        }
        for (let gy = -gridHalfW; gy <= gridHalfW; gy += 1) {
            const p1 = project3D(-gridHalfL, gy, 0);
            const p2 = project3D(gridHalfL, gy, 0);
            ctx.beginPath();
            ctx.moveTo(p1.screenX, p1.screenY);
            ctx.lineTo(p2.screenX, p2.screenY);
            ctx.stroke();
        }

        if (mode === "dem_surface_3d") {
            // Render 3D DEM Cargo Elevation Surface Mesh + Bed Floor Plane
            const grid = demHeatmap.grid_z;
            const rows = grid.length;
            const cols = rows > 0 ? grid[0].length : 0;
            const zMin = demHeatmap.bed_floor_z;
            const zMax = Math.max(demHeatmap.max_z, zMin + 0.25);

            // Draw Bed Floor Z_floor reference rectangle
            if (rows > 1 && cols > 1) {
                const x0 = demHeatmap.x_coords[0];
                const x1 = demHeatmap.x_coords[cols - 1];
                const y0 = demHeatmap.y_coords[0];
                const y1 = demHeatmap.y_coords[rows - 1];
                const fCorners = [
                    project3D(x0, y0, zMin),
                    project3D(x1, y0, zMin),
                    project3D(x1, y1, zMin),
                    project3D(x0, y1, zMin)
                ];
                ctx.fillStyle = "rgba(14, 165, 233, 0.14)";
                ctx.strokeStyle = "rgba(56, 189, 248, 0.7)";
                ctx.lineWidth = 1.5;
                ctx.beginPath();
                ctx.moveTo(fCorners[0].screenX, fCorners[0].screenY);
                for (let idx = 1; idx < fCorners.length; idx += 1) {
                    ctx.lineTo(fCorners[idx].screenX, fCorners[idx].screenY);
                }
                ctx.closePath();
                ctx.fill();
                ctx.stroke();

                // Painter's algorithm sorted surface quads
                interface QuadItem {
                    pts: { screenX: number; screenY: number }[];
                    depth: number;
                    color: string;
                }
                const quads: QuadItem[] = [];
                for (let r = 0; r < rows - 1; r += 1) {
                    for (let c = 0; c < cols - 1; c += 1) {
                        const xA = demHeatmap.x_coords[c];
                        const xB = demHeatmap.x_coords[c + 1];
                        const yA = demHeatmap.y_coords[r];
                        const yB = demHeatmap.y_coords[r + 1];

                        const z00 = grid[r][c];
                        const z10 = grid[r][c + 1];
                        const z11 = grid[r + 1][c + 1];
                        const z01 = grid[r + 1][c];

                        const p00 = project3D(xA, yA, z00);
                        const p10 = project3D(xB, yA, z10);
                        const p11 = project3D(xB, yB, z11);
                        const p01 = project3D(xA, yB, z01);

                        const meanZ = 0.25 * (z00 + z10 + z11 + z01);
                        const norm = (meanZ - zMin) / Math.max(zMax - zMin, 0.05);
                        const [red, green, blue] = mapElevationToThermalRgb(norm);

                        quads.push({
                            pts: [p00, p10, p11, p01],
                            depth: 0.25 * (p00.depthKey + p10.depthKey + p11.depthKey + p01.depthKey),
                            color: `rgba(${red}, ${green}, ${blue}, 0.88)`
                        });
                    }
                }
                quads.sort((a, b) => a.depth - b.depth);
                ctx.strokeStyle = "rgba(15, 23, 42, 0.35)";
                ctx.lineWidth = 0.6;
                for (const q of quads) {
                    ctx.fillStyle = q.color;
                    ctx.beginPath();
                    ctx.moveTo(q.pts[0].screenX, q.pts[0].screenY);
                    ctx.lineTo(q.pts[1].screenX, q.pts[1].screenY);
                    ctx.lineTo(q.pts[2].screenX, q.pts[2].screenY);
                    ctx.lineTo(q.pts[3].screenX, q.pts[3].screenY);
                    ctx.closePath();
                    ctx.fill();
                    ctx.stroke();
                }
            }
        } else {
            // 3D Point Cloud Rendering sorted back-to-front
            const projectedPoints = points.map((pt) => {
                const proj = project3D(pt.x, pt.y, pt.z);
                let fillStyle = "#64748b";
                let radius = 2.0;

                if (pt.region === "ground") {
                    fillStyle = "rgba(100, 116, 139, 0.45)";
                    radius = 1.4;
                } else if (pt.region === "cabin") {
                    fillStyle = "#38bdf8";
                    radius = 2.2;
                } else if (pt.region === "bed_wall") {
                    fillStyle = "#2dd4bf";
                    radius = 2.1;
                } else {
                    const [r, g, b] = mapElevationToThermalRgb(pt.elevation_norm);
                    fillStyle = `rgb(${r}, ${g}, ${b})`;
                    radius = 2.6;
                }

                return {
                    screenX: proj.screenX,
                    screenY: proj.screenY,
                    depthKey: proj.depthKey,
                    fillStyle,
                    radius
                };
            });

            projectedPoints.sort((a, b) => a.depthKey - b.depthKey);

            for (const p of projectedPoints) {
                ctx.fillStyle = p.fillStyle;
                ctx.beginPath();
                ctx.arc(p.screenX, p.screenY, p.radius, 0, Math.PI * 2);
                ctx.fill();
            }
        }

        // Draw 3D Oriented Bounding Box (OBB) Wireframe & Metric Labels
        if (showObbBox) {
            const hl = dimensions.length_m / 2;
            const hw = dimensions.width_m / 2;
            const hh = dimensions.height_m;

            const corners = [
                project3D(-hl, -hw, 0),
                project3D(hl, -hw, 0),
                project3D(hl, hw, 0),
                project3D(-hl, hw, 0),
                project3D(-hl, -hw, hh),
                project3D(hl, -hw, hh),
                project3D(hl, hw, hh),
                project3D(-hl, hw, hh)
            ];

            const edges: [number, number][] = [
                [0, 1], [1, 2], [2, 3], [3, 0],
                [4, 5], [5, 6], [6, 7], [7, 4],
                [0, 4], [1, 5], [2, 6], [3, 7]
            ];

            ctx.strokeStyle = "rgba(250, 204, 21, 0.82)";
            ctx.lineWidth = 1.6;
            ctx.setLineDash([5, 4]);
            for (const [i, j] of edges) {
                ctx.beginPath();
                ctx.moveTo(corners[i].screenX, corners[i].screenY);
                ctx.lineTo(corners[j].screenX, corners[j].screenY);
                ctx.stroke();
            }
            ctx.setLineDash([]);

            // Draw dimension text badges on OBB edges
            const midLength = project3D(0, hw + 0.35, 0);
            const midWidth = project3D(hl + 0.35, 0, 0);
            const midHeight = project3D(-hl - 0.25, -hw - 0.25, hh * 0.5);

            ctx.font = "600 11px JetBrains Mono, monospace";
            ctx.fillStyle = "#fde047";
            ctx.fillText(`L = ${dimensions.length_m.toFixed(2)}m`, midLength.screenX - 30, midLength.screenY);
            ctx.fillText(`W = ${dimensions.width_m.toFixed(2)}m`, midWidth.screenX - 20, midWidth.screenY);
            ctx.fillText(`H = ${dimensions.height_m.toFixed(2)}m`, midHeight.screenX - 35, midHeight.screenY);
        }
    }, [points, demHeatmap, dimensions, cargoVolume, mode, yawRad, pitchRad, zoomScale, showObbBox]);

    return (
        <div className="flex flex-col h-full bg-slate-900/90 border border-slate-800 rounded-xl overflow-hidden">
            {/* Viewer Header & Mode Switcher */}
            <div className="flex flex-wrap items-center justify-between gap-2 px-4 py-2.5 bg-slate-900 border-b border-slate-800">
                <div className="flex items-center gap-2">
                    <span className="inline-block w-2.5 h-2.5 rounded-full bg-cyan-400 animate-pulse" />
                    <span className="text-xs font-semibold uppercase tracking-wider text-slate-200">
                        3D Metrology & DEM Elevation Viewer
                    </span>
                    <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-cyan-950/80 text-cyan-300 border border-cyan-800/60">
                        {depthSource}
                    </span>
                </div>

                <div className="flex items-center gap-1.5">
                    <button
                        type="button"
                        onClick={() => setMode("point_cloud_3d")}
                        className={`flex items-center gap-1.5 px-2.5 py-1 rounded text-xs font-medium transition ${
                            mode === "point_cloud_3d"
                                ? "bg-cyan-600 text-white shadow-sm"
                                : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                        }`}
                    >
                        <Box className="w-3.5 h-3.5" />
                        3D Point Cloud
                    </button>
                    <button
                        type="button"
                        onClick={() => setMode("dem_surface_3d")}
                        className={`flex items-center gap-1.5 px-2.5 py-1 rounded text-xs font-medium transition ${
                            mode === "dem_surface_3d"
                                ? "bg-cyan-600 text-white shadow-sm"
                                : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                        }`}
                    >
                        <Layers className="w-3.5 h-3.5" />
                        3D DEM Mesh
                    </button>
                    <button
                        type="button"
                        onClick={() => setMode("dem_heatmap_2d")}
                        className={`flex items-center gap-1.5 px-2.5 py-1 rounded text-xs font-medium transition ${
                            mode === "dem_heatmap_2d"
                                ? "bg-cyan-600 text-white shadow-sm"
                                : "bg-slate-800 text-slate-300 hover:bg-slate-700"
                        }`}
                    >
                        <Map className="w-3.5 h-3.5" />
                        2.5D Heatmap
                    </button>
                </div>
            </div>

            {/* Interactive Canvas Area */}
            <div className="relative flex-1 min-h-[360px] select-none">
                <canvas
                    ref={canvasRef}
                    onMouseDown={handleMouseDown}
                    onMouseMove={handleMouseMove}
                    onMouseUp={handleMouseUp}
                    onMouseLeave={handleMouseUp}
                    onWheel={handleWheel}
                    className={`w-full h-full block ${
                        mode === "dem_heatmap_2d" ? "cursor-crosshair" : "cursor-grab active:cursor-grabbing"
                    }`}
                />

                {/* Floating Controls Overlay */}
                {mode !== "dem_heatmap_2d" && (
                    <div className="absolute top-3 right-3 flex flex-col gap-1.5 bg-slate-900/85 backdrop-blur border border-slate-700/80 p-1.5 rounded-lg">
                        <button
                            type="button"
                            onClick={() => setZoomScale((z) => Math.min(2.6, z * 1.15))}
                            title="Zoom In"
                            className="p-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200"
                        >
                            <ZoomIn className="w-4 h-4" />
                        </button>
                        <button
                            type="button"
                            onClick={() => setZoomScale((z) => Math.max(0.55, z * 0.87))}
                            title="Zoom Out"
                            className="p-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200"
                        >
                            <ZoomOut className="w-4 h-4" />
                        </button>
                        <button
                            type="button"
                            onClick={resetCamera}
                            title="Reset 3D View"
                            className="p-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200"
                        >
                            <RotateCcw className="w-4 h-4" />
                        </button>
                        <button
                            type="button"
                            onClick={() => setShowObbBox((v) => !v)}
                            className={`px-1.5 py-1 rounded text-[10px] font-mono font-semibold ${
                                showObbBox
                                    ? "bg-amber-500/20 text-amber-300 border border-amber-500/40"
                                    : "bg-slate-800 text-slate-400"
                            }`}
                        >
                            OBB
                        </button>
                    </div>
                )}

                {/* Legend & Telemetry Footer inside Canvas */}
                <div className="absolute bottom-2.5 left-3 right-3 flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 rounded-lg bg-slate-950/80 backdrop-blur border border-slate-800 text-[11px] font-mono text-slate-300">
                    {mode === "dem_heatmap_2d" ? (
                        <span>
                            {hoverInfo ??
                                `Hover cells to inspect elevation | Floor Z_floor = ${demHeatmap.bed_floor_z.toFixed(2)}m | Peak Z = ${demHeatmap.max_z.toFixed(2)}m`}
                        </span>
                    ) : (
                        <div className="flex flex-wrap items-center gap-3">
                            <span className="flex items-center gap-1">
                                <span className="w-2.5 h-2.5 rounded-full bg-sky-400 inline-block" />
                                Cabin
                            </span>
                            <span className="flex items-center gap-1">
                                <span className="w-2.5 h-2.5 rounded-full bg-teal-400 inline-block" />
                                Truck Bed
                            </span>
                            <span className="flex items-center gap-1">
                                <span className="w-2.5 h-2.5 rounded-full bg-amber-400 inline-block" />
                                Cargo DEM ({cargoVolume.net_volume_m3.toFixed(2)} m³)
                            </span>
                            <span className="flex items-center gap-1">
                                <span className="w-2.5 h-2.5 rounded-full bg-yellow-300 inline-block" />
                                2.5D PCA OBB
                            </span>
                        </div>
                    )}
                    <span className="text-slate-400">
                        {mode === "dem_heatmap_2d"
                            ? `Occupied: ${cargoVolume.occupied_cells} cells`
                            : "Drag to Rotate 360° • Scroll to Zoom"}
                    </span>
                </div>
            </div>
        </div>
    );
};
