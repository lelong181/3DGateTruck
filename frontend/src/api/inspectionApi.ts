import {
    HistoryListResponse,
    InspectionFullResponse,
    ReferenceStoresResponse,
    SampleTruckItem,
    VideoSampleItem
} from "../types/inspection";

const API_BASE_URL = "/api/v1";

export interface InspectRequestOptions {
    sideImageFile?: File | null;
    topCargoImageFile?: File | null;
    pointCloudFile?: File | null;
    sampleId?: string | null;
    plateNumber?: string;
    axleOverride?: number | null;
    bedFloorHeight?: number | null;
    forceMonocularDepth?: boolean;
}

export interface InspectVideoRequestOptions {
    videoFile?: File | null;
    topCargoImageFile?: File | null;
    videoSampleId?: string | null;
    plateNumber?: string;
    axleOverride?: number | null;
    bedFloorHeight?: number | null;
    materialOverride?: string;
}

export async function runTruckInspection(
    options: InspectRequestOptions
): Promise<InspectionFullResponse> {
    const formData = new FormData();

    if (options.sideImageFile) {
        formData.append("side_image", options.sideImageFile);
    }
    if (options.topCargoImageFile) {
        formData.append("top_cargo_image", options.topCargoImageFile);
    }
    if (options.pointCloudFile) {
        formData.append("point_cloud_file", options.pointCloudFile);
    }
    if (options.sampleId) {
        formData.append("sample_id", options.sampleId);
    }
    if (options.plateNumber && options.plateNumber.trim() !== "") {
        formData.append("plate_number", options.plateNumber.trim());
    }
    if (options.axleOverride !== undefined && options.axleOverride !== null) {
        formData.append("axle_override", String(options.axleOverride));
    }
    if (options.bedFloorHeight !== undefined && options.bedFloorHeight !== null) {
        formData.append("bed_floor_height", String(options.bedFloorHeight));
    }
    formData.append("force_monocular_depth", options.forceMonocularDepth ? "true" : "false");

    const response = await fetch(`${API_BASE_URL}/inspect`, {
        method: "POST",
        body: formData
    });

    if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`Inspection request failed (${response.status}): ${errorText}`);
    }

    return (await response.json()) as InspectionFullResponse;
}

export async function runVideoGateInspection(
    options: InspectVideoRequestOptions
): Promise<InspectionFullResponse> {
    const formData = new FormData();

    if (options.videoFile) {
        formData.append("video_file", options.videoFile);
    }
    if (options.topCargoImageFile) {
        formData.append("top_cargo_image", options.topCargoImageFile);
    }
    if (options.videoSampleId) {
        formData.append("video_sample_id", options.videoSampleId);
    }
    if (options.plateNumber && options.plateNumber.trim() !== "") {
        formData.append("plate_number", options.plateNumber.trim());
    }
    if (options.axleOverride !== undefined && options.axleOverride !== null) {
        formData.append("axle_override", String(options.axleOverride));
    }
    if (options.bedFloorHeight !== undefined && options.bedFloorHeight !== null) {
        formData.append("bed_floor_height", String(options.bedFloorHeight));
    }
    if (options.materialOverride && options.materialOverride !== "auto") {
        formData.append("material_override", options.materialOverride);
    }

    const response = await fetch(`${API_BASE_URL}/inspect-video`, {
        method: "POST",
        body: formData
    });

    if (!response.ok) {
        const errorText = await response.text();
        throw new Error(`Video inspection failed (${response.status}): ${errorText}`);
    }

    return (await response.json()) as InspectionFullResponse;
}

export async function fetchSampleTrucks(): Promise<SampleTruckItem[]> {
    const response = await fetch(`${API_BASE_URL}/samples`);
    if (!response.ok) {
        throw new Error(`Failed to fetch sample trucks (${response.status})`);
    }
    return (await response.json()) as SampleTruckItem[];
}

export async function fetchVideoSamples(): Promise<VideoSampleItem[]> {
    const response = await fetch(`${API_BASE_URL}/video-samples`);
    if (!response.ok) {
        throw new Error(`Failed to fetch video samples (${response.status})`);
    }
    return (await response.json()) as VideoSampleItem[];
}

export async function fetchInspectionHistory(limit = 100): Promise<HistoryListResponse> {
    const response = await fetch(`${API_BASE_URL}/history?limit=${limit}`);
    if (!response.ok) {
        throw new Error(`Failed to fetch inspection history (${response.status})`);
    }
    return (await response.json()) as HistoryListResponse;
}

export async function runAllBenchmarkSamples(
    forceMonocularDepth = false
): Promise<HistoryListResponse> {
    const response = await fetch(
        `${API_BASE_URL}/benchmark/run-all?force_monocular_depth=${forceMonocularDepth}`,
        { method: "POST" }
    );
    if (!response.ok) {
        throw new Error(`Benchmark batch execution failed (${response.status})`);
    }
    return (await response.json()) as HistoryListResponse;
}

export async function fetchReferenceStores(): Promise<ReferenceStoresResponse> {
    const response = await fetch(`${API_BASE_URL}/reference-stores`);
    if (!response.ok) {
        throw new Error(`Failed to fetch reference stores (${response.status})`);
    }
    return (await response.json()) as ReferenceStoresResponse;
}

export function getCsvExportUrl(): string {
    return `${API_BASE_URL}/history/export-csv`;
}
