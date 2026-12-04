/** Types for the pipeline -> viewer contract (schemas/corridor_manifest.schema.json). */

export type Vec3 = [number, number, number];

export interface CalibrationOffset {
  east_m: number;
  north_m: number;
  up_m: number;
  heading_deg: number;
  pitch_deg: number;
  roll_deg: number;
  scale: number;
}

export interface ManifestChunk {
  chunk_id: string;
  tileset_url: string;
  splat_count: number;
  bbox_enu: { min: Vec3; max: Vec3 };
  s_range_m?: [number, number];
  format?: string;
  size_bytes?: number;
}

export interface TrajectoryPoint {
  s_m: number;
  pos: Vec3;
  forward: Vec3;
}

export interface TransitionSettings {
  fade_start_altitude_m: number;
  fade_end_altitude_m: number;
  clip_activate_altitude_m: number;
  street_eye_height_m: number;
  free_roam_lateral_limit_m: number;
  clip_half_width_m?: number;
}

export interface CorridorManifest {
  corridor_id: string;
  display_name?: string;
  camera_type: "regular" | "equirectangular_360";
  anchor_wgs84: { lat: number; lon: number; alt_m: number };
  calibration_offset: Partial<CalibrationOffset>;
  chunks: ManifestChunk[];
  trajectory_enu: TrajectoryPoint[];
  clipping_polygon_wgs84: [number, number][];
  /** Measured road-surface edges, corridor-local ENU at road level (pipeline ground-seed pass). */
  road_surface?: { left: Vec3[]; right: Vec3[] };
  transition: Partial<TransitionSettings>;
  metrics?: Record<string, number | string | boolean | null>;
  /** relative URLs of optional semantic layers */
  overlays?: { roads?: string; buildings?: string; sensors?: string };
}

export interface CorridorIndexEntry {
  id: string;
  display_name: string;
  camera_type: string;
  manifest_url: string;
}

export const DEFAULT_CALIBRATION: CalibrationOffset = {
  east_m: 0, north_m: 0, up_m: 0, heading_deg: 0, pitch_deg: 0, roll_deg: 0, scale: 1,
};

export const DEFAULT_TRANSITION: TransitionSettings = {
  fade_start_altitude_m: 120,
  fade_end_altitude_m: 35,
  clip_activate_altitude_m: 45,
  street_eye_height_m: 1.8,
  free_roam_lateral_limit_m: 8,
};

async function fetchJson<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return (await r.json()) as T;
}

export async function loadIndex(baseUrl: string): Promise<CorridorIndexEntry[]> {
  const data = await fetchJson<{ corridors: CorridorIndexEntry[] }>(`${baseUrl}/corridors_index.json`);
  return data.corridors;
}

export async function loadManifest(url: string): Promise<CorridorManifest> {
  const m = await fetchJson<CorridorManifest>(url);
  if (!m.trajectory_enu?.length || !m.chunks) throw new Error(`${url}: manifest missing trajectory or chunks`);
  return m;
}
