import React, { useEffect, useState } from "react";
import {
    Activity,
    BarChart3,
    Database,
    Scan,
    ShieldCheck,
    Truck
} from "lucide-react";
import {
    fetchInspectionHistory,
    fetchReferenceStores,
    fetchSampleTrucks,
    fetchVideoSamples,
    runTruckInspection,
    runVideoGateInspection
} from "./api/inspectionApi";
import { HistoryBenchmarkView } from "./components/HistoryBenchmarkView";
import { LiveInspectionWorkspace } from "./components/LiveInspectionWorkspace";
import { ReferenceStoreView } from "./components/ReferenceStoreView";
import {
    HistoryListResponse,
    InspectionFullResponse,
    ReferenceStoresResponse,
    SampleTruckItem,
    VideoSampleItem
} from "./types/inspection";

type ActiveTab = "live_gate" | "history_benchmark" | "reference_specs";

export const App: React.FC = () => {
    const [activeTab, setActiveTab] = useState<ActiveTab>("live_gate");
    const [samples, setSamples] = useState<SampleTruckItem[]>([]);
    const [videoSamples, setVideoSamples] = useState<VideoSampleItem[]>([]);
    const [currentResult, setCurrentResult] = useState<InspectionFullResponse | null>(null);
    const [historyData, setHistoryData] = useState<HistoryListResponse | null>(null);
    const [referenceStores, setReferenceStores] = useState<ReferenceStoresResponse | null>(null);
    const [isLoadingBoot, setIsLoadingBoot] = useState<boolean>(true);

    const loadHistory = async () => {
        try {
            const hist = await fetchInspectionHistory(100);
            setHistoryData(hist);
        } catch (err) {
            console.error("Failed to load history:", err);
        }
    };

    useEffect(() => {
        const bootstrapDashboard = async () => {
            setIsLoadingBoot(true);
            try {
                const [loadedSamples, loadedVideos, loadedHistory, loadedStores] = await Promise.all([
                    fetchSampleTrucks(),
                    fetchVideoSamples(),
                    fetchInspectionHistory(100),
                    fetchReferenceStores()
                ]);
                setSamples(loadedSamples);
                setVideoSamples(loadedVideos);
                setHistoryData(loadedHistory);
                setReferenceStores(loadedStores);

                // Boot directly into a REAL Gate Video Inspection (VID-002 Quarry Checkpoint Truck)
                const defaultVideo =
                    loadedVideos.find((v) => v.sample_id === "VID-002") ?? loadedVideos[0];
                if (defaultVideo) {
                    const initialVideoRes = await runVideoGateInspection({
                        videoSampleId: defaultVideo.sample_id,
                        plateNumber: defaultVideo.plate_number
                    });
                    setCurrentResult(initialVideoRes);
                } else if (loadedSamples.length > 0) {
                    const initialResult = await runTruckInspection({
                        sampleId: loadedSamples[0].sample_id,
                        plateNumber: loadedSamples[0].plate_number,
                        forceMonocularDepth: false
                    });
                    setCurrentResult(initialResult);
                }
            } catch (err) {
                console.error("Bootstrap error:", err);
            } finally {
                setIsLoadingBoot(false);
            }
        };

        void bootstrapDashboard();
    }, []);

    const handleInspectionSuccess = (result: InspectionFullResponse) => {
        setCurrentResult(result);
        void loadHistory();
    };

    return (
        <div className="min-h-screen flex flex-col bg-slate-950 text-slate-100">
            {/* Industrial Gate Control Top Navigation Header */}
            <header className="sticky top-0 z-30 bg-slate-900/95 backdrop-blur border-b border-slate-800 px-6 py-3">
                <div className="max-w-[1600px] mx-auto flex flex-wrap items-center justify-between gap-4">
                    <div className="flex items-center gap-3">
                        <div className="p-2.5 rounded-xl bg-gradient-to-br from-cyan-500 to-blue-600 text-white shadow-lg shadow-cyan-950">
                            <Truck className="w-6 h-6" />
                        </div>
                        <div>
                            <div className="flex items-center gap-2">
                                <h1 className="text-base font-extrabold tracking-tight text-white uppercase">
                                    AI 3D Gate Truck Inspection System
                                </h1>
                                <span className="text-[10px] font-mono font-semibold px-2 py-0.5 rounded bg-cyan-950 text-cyan-300 border border-cyan-800">
                                    v2.0 • Video-First 3D Metrology
                                </span>
                            </div>
                            <p className="text-xs text-slate-400">
                                Đo Thể Tích (m³), Khối Lượng (tấn/kg) & Trọng Lượng (kN) Vật Liệu Rời Từ
                                Video Camera Cổng Nhà Máy
                            </p>
                        </div>
                    </div>

                    {/* Main Navigation Tabs */}
                    <nav className="flex items-center gap-2">
                        <button
                            type="button"
                            onClick={() => setActiveTab("live_gate")}
                            className={`flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-semibold transition ${
                                activeTab === "live_gate"
                                    ? "bg-cyan-600 text-white shadow-md shadow-cyan-950"
                                    : "bg-slate-800/80 text-slate-300 hover:bg-slate-800"
                            }`}
                        >
                            <Scan className="w-4 h-4" />
                            Kiểm Tra Video & Cổng Live
                        </button>

                        <button
                            type="button"
                            onClick={() => {
                                setActiveTab("history_benchmark");
                                void loadHistory();
                            }}
                            className={`flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-semibold transition ${
                                activeTab === "history_benchmark"
                                    ? "bg-cyan-600 text-white shadow-md shadow-cyan-950"
                                    : "bg-slate-800/80 text-slate-300 hover:bg-slate-800"
                            }`}
                        >
                            <BarChart3 className="w-4 h-4" />
                            Nhật Ký Cân & Đánh Giá (MAE/MAPE)
                            {historyData && (
                                <span className="px-1.5 py-0.2 rounded-full bg-slate-950/70 text-cyan-300 font-mono text-[10px]">
                                    {historyData.summary.total_inspections}
                                </span>
                            )}
                        </button>

                        <button
                            type="button"
                            onClick={() => setActiveTab("reference_specs")}
                            className={`flex items-center gap-2 px-3.5 py-2 rounded-lg text-xs font-semibold transition ${
                                activeTab === "reference_specs"
                                    ? "bg-cyan-600 text-white shadow-md shadow-cyan-950"
                                    : "bg-slate-800/80 text-slate-300 hover:bg-slate-800"
                            }`}
                        >
                            <Database className="w-4 h-4" />
                            Kho Tham Chiếu C_mat & C_veh
                        </button>
                    </nav>

                    <div className="hidden 2xl:flex items-center gap-3 text-xs font-mono text-slate-400 bg-slate-950/80 border border-slate-800 px-3 py-1.5 rounded-lg">
                        <span className="flex items-center gap-1.5 text-emerald-400">
                            <Activity className="w-3.5 h-3.5 animate-pulse" />
                            GATE-01 VIDEO LIVE
                        </span>
                        <span>|</span>
                        <span className="flex items-center gap-1 text-cyan-300">
                            <ShieldCheck className="w-3.5 h-3.5" />
                            ODCR:{" "}
                            {historyData
                                ? `${historyData.summary.overload_detection_compliance_rate_percent.toFixed(0)}%`
                                : "100%"}
                        </span>
                    </div>
                </div>
            </header>

            <main className="flex-1 max-w-[1600px] w-full mx-auto px-6 py-5">
                {isLoadingBoot && !currentResult ? (
                    <div className="h-96 flex flex-col items-center justify-center gap-3 text-slate-400">
                        <div className="w-8 h-8 border-2 border-cyan-400 border-t-transparent rounded-full animate-spin" />
                        <span className="text-xs font-mono uppercase tracking-wider">
                            Đang Khởi Tạo Pipeline Video 2D-to-3D & Phân Tích Video Cổng Mẫu...
                        </span>
                    </div>
                ) : (
                    <>
                        {activeTab === "live_gate" && (
                            <LiveInspectionWorkspace
                                samples={samples}
                                videoSamples={videoSamples}
                                currentResult={currentResult}
                                onInspectionSuccess={handleInspectionSuccess}
                            />
                        )}
                        {activeTab === "history_benchmark" && (
                            <HistoryBenchmarkView
                                historyData={historyData}
                                onRefresh={() => void loadHistory()}
                                onBatchUpdated={(updated) => setHistoryData(updated)}
                            />
                        )}
                        {activeTab === "reference_specs" && (
                            <ReferenceStoreView stores={referenceStores} />
                        )}
                    </>
                )}
            </main>
        </div>
    );
};

export default App;
