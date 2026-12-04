/**
 * Semantic layers on top of a corridor (the J-DTP "surface infrastructure" and
 * simulation-overlay story):
 *  - roads: OSM roads drawn as lane-width bands, plus signal and crossing markers
 *    (overlays/roads.geojson written by `python -m pipeline.cli overlays`)
 *  - flood: a water surface at the road level plus a depth slider. This is a uniform-depth
 *    what-if scenario, NOT a hydraulic model.
 *  - sensors: point sensors from a SensorSource. The default source is SIMULATED and
 *    labelled so. LiveJsonSensorSource polls a URL for real feeds.
 *
 * Everything goes through the corridor frame, so overlays follow the calibration gizmo.
 */
import * as Cesium from "cesium";
import { corridorFrame, ecefToGeodetic, geodeticToEcef, mul, transformPoint } from "./enu";
import { DEFAULT_CALIBRATION, type Vec3 } from "./manifest";
import type { Corridor } from "./corridor";
import { bufferPath, type Trajectory } from "./trajectory";

// ---------------------------------------------------------------- pure helpers

export const LANE_WIDTH_M = 3.3;

export interface RoadProps {
  kind: "road" | "signal" | "crossing";
  highway?: string;
  name?: string | null;
  lanes?: number;
  lanes_tagged?: boolean;
  oneway?: boolean;
  width_m?: number | null;
  crossing?: string | null;
}

export interface GeoFeature {
  type: "Feature";
  geometry: { type: "LineString"; coordinates: [number, number][] } | { type: "Point"; coordinates: [number, number] };
  properties: RoadProps;
}

/** Carriageway width: the tagged width if present, otherwise lanes x 3.3 m. */
export function roadWidthM(p: RoadProps): number {
  if (p.width_m && p.width_m > 0) return p.width_m;
  return Math.max(1, p.lanes ?? 2) * LANE_WIDTH_M;
}

const ROAD_COLORS: Record<string, string> = {
  motorway: "#e8618c", trunk: "#f08c5a", primary: "#f5b94d", secondary: "#e9e26a", tertiary: "#b8e07a",
};
export function roadColor(highway = ""): string {
  return ROAD_COLORS[highway.replace(/_link$/, "")] ?? "#9fb3c8";
}

export interface BuildingFeature {
  type: "Feature";
  geometry: { type: "Polygon"; coordinates: [number, number][][] };
  properties: { kind: "building"; name?: string | null; height_m: number; min_height_m: number; height_tagged: boolean };
}

/** Facade tint by height: near-white low-rise, towers a faint cool grey (reads well on clean and satellite maps). */
/** Buildings closer than this to the drive path are hidden at street level. */
export const NEAR_STREET_M = 30;

/** Whether a footprint (local EN metres) comes within `d` of the path polyline, or contains part of it. */
export function ringNearPath(ring: [number, number][], path: [number, number][], d: number): boolean {
  const segDist = (p: [number, number], a: [number, number], b: [number, number]) => {
    const dx = b[0] - a[0], dy = b[1] - a[1];
    const t = Math.max(0, Math.min(1, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / (dx * dx + dy * dy || 1)));
    return Math.hypot(p[0] - a[0] - t * dx, p[1] - a[1] - t * dy);
  };
  const inside = (p: [number, number]) => {
    let k = false;
    for (let i = 0, j = ring.length - 1; i < ring.length; j = i++)
      if ((ring[i][1] > p[1]) !== (ring[j][1] > p[1]) &&
          p[0] < ((ring[j][0] - ring[i][0]) * (p[1] - ring[i][1])) / (ring[j][1] - ring[i][1]) + ring[i][0]) k = !k;
    return k;
  };
  for (const q of ring) for (let i = 1; i < path.length; i++) if (segDist(q, path[i - 1], path[i]) <= d) return true;
  for (const p of path) {
    if (inside(p)) return true;
    for (let i = 0; i < ring.length; i++) if (segDist(p, ring[i], ring[(i + 1) % ring.length]) <= d) return true;
  }
  return false;
}

export function buildingColor(h: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, (h - 8) / 150));
  return [0.95 - 0.13 * t, 0.95 - 0.1 * t, 0.96 - 0.05 * t];
}

/** lon/lat -> the corridor's *uncalibrated* local ENU (calibration is applied later by worldFromLocal). */
export function lonLatToLocal(anchor: { lat: number; lon: number; alt_m: number }, lon: number, lat: number): Vec3 {
  const inv = corridorFrame(anchor, DEFAULT_CALIBRATION).localFromWorld;
  return transformPoint(inv, geodeticToEcef(lat, lon, anchor.alt_m));
}

/** Road-surface height under a local point: z of the nearest trajectory sample (trajectory is road level). */
export function surfaceZ(traj: Trajectory, p: Vec3): number {
  return traj.position(traj.project(p).s)[2];
}

export interface SensorReading {
  id: string;
  kind: "water_level" | "rainfall" | "traffic" | "air_quality";
  label: string;
  value: number;
  unit: string;
  /** corridor-local position (east, north, up) or lon/lat for live feeds */
  local?: Vec3;
  lonLat?: [number, number];
  simulated: boolean;
  updated: string;
}

export interface SensorSource {
  readonly name: string;
  readonly simulated: boolean;
  read(): Promise<SensorReading[]>;
}

/** Small deterministic PRNG so simulated sensors are stable per corridor. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function hashString(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
}

const SIM_KINDS: { kind: SensorReading["kind"]; label: string; unit: string; base: number; amp: number }[] = [
  { kind: "water_level", label: "Water level", unit: "cm", base: 12, amp: 10 },
  { kind: "rainfall", label: "Rainfall", unit: "mm/h", base: 4, amp: 4 },
  { kind: "traffic", label: "Traffic", unit: "veh/min", base: 35, amp: 15 },
  { kind: "air_quality", label: "PM2.5", unit: "µg/m³", base: 38, amp: 12 },
];

/**
 * Placeholder sensors spread along the corridor, roadside, alternating sides.
 * Values follow smooth deterministic curves in time. These are NOT real data.
 */
export class SimulatedSensorSource implements SensorSource {
  readonly name = "simulated";
  readonly simulated = true;
  private readonly sites: { kind: (typeof SIM_KINDS)[number]; local: Vec3; phase: number; id: string }[] = [];

  constructor(traj: Trajectory, corridorId: string, private readonly now: () => number = () => Date.now()) {
    const rnd = mulberry32(hashString(corridorId));
    const n = Math.max(2, Math.min(8, Math.round(traj.length / 40)));
    for (let i = 0; i < n; i++) {
      const s = ((i + 0.5) / n) * traj.length;
      const p = traj.position(s);
      const f = traj.forward(s);
      const side = i % 2 === 0 ? 1 : -1; // right/left of travel
      const off = 9 + rnd() * 4;
      const local: Vec3 = [p[0] + f[1] * off * side, p[1] - f[0] * off * side, p[2]];
      const kind = SIM_KINDS[i % SIM_KINDS.length];
      this.sites.push({ kind, local, phase: rnd() * Math.PI * 2, id: `sim-${corridorId}-${i}` });
    }
  }

  async read(): Promise<SensorReading[]> {
    const t = this.now() / 1000;
    const updated = new Date(this.now()).toISOString();
    return this.sites.map(({ kind, local, phase, id }) => ({
      id, kind: kind.kind, label: kind.label, unit: kind.unit, local, simulated: true, updated,
      value: Math.max(0, Math.round((kind.base + kind.amp * Math.sin(t / 30 + phase)) * 10) / 10),
    }));
  }
}

/**
 * Adapter for a live feed: GET `url` returning
 * `[{id, kind, label, value, unit, lon, lat, updated}]` (e.g. a small proxy in front of a
 * flood-gauge or traffic API). Kept deliberately thin so a city data platform can plug in.
 */
export class LiveJsonSensorSource implements SensorSource {
  readonly simulated = false;
  constructor(readonly name: string, private readonly url: string) {}

  async read(): Promise<SensorReading[]> {
    const r = await fetch(this.url);
    if (!r.ok) throw new Error(`${this.url}: HTTP ${r.status}`);
    const rows = (await r.json()) as (Omit<SensorReading, "simulated" | "lonLat"> & { lon: number; lat: number })[];
    return rows.map(({ lon, lat, ...rest }) => ({ ...rest, lonLat: [lon, lat] as [number, number], simulated: false }));
  }
}

const SENSOR_COLORS: Record<SensorReading["kind"], string> = {
  water_level: "#3fa9f5", rainfall: "#7fd1ff", traffic: "#ffb347", air_quality: "#b48cff",
};

// ---------------------------------------------------------------- Cesium layers

export class OverlayLayers {
  private readonly roads = new Cesium.CustomDataSource("roads");
  private readonly flood = new Cesium.CustomDataSource("flood");
  private readonly sensors = new Cesium.CustomDataSource("sensors");
  private roadFeatures: GeoFeature[] = [];
  private buildingFeatures: BuildingFeature[] = [];
  /** [0] = away from the street, [1] = within NEAR_STREET_M of the path (hidden at street level). */
  private buildingPrims: Cesium.Primitive[] = [];
  private buildingsOn = true;
  private streetMode = false;
  private floodDepth = 0.3;
  private sensorSource?: SensorSource;
  private sensorTimer?: number;
  private readonly onFrame = () => this.rebuild();

  constructor(private readonly viewer: Cesium.Viewer, private readonly corridor: Corridor, private readonly baseUrl: string) {
    for (const ds of [this.roads, this.flood, this.sensors]) {
      ds.show = false;
      void viewer.dataSources.add(ds);
    }
    corridor.onFrameChange(this.onFrame);
  }

  private async fetchFeatures<T>(rel: string | undefined, what: string): Promise<T[]> {
    if (!rel) return [];
    try {
      const r = await fetch(new URL(rel, new URL(this.baseUrl, window.location.href)).href);
      if (r.ok) return ((await r.json()) as { features: T[] }).features;
    } catch (e) {
      console.warn(`${what} overlay failed to load`, e);
    }
    return [];
  }

  async load(sensorSource?: SensorSource): Promise<{ roads: number; buildings: number }> {
    const o = this.corridor.manifest.overlays;
    [this.roadFeatures, this.buildingFeatures] = await Promise.all([
      this.fetchFeatures<GeoFeature>(o?.roads, "road"),
      this.fetchFeatures<BuildingFeature>(o?.buildings, "building"),
    ]);
    this.sensorSource = sensorSource ?? new SimulatedSensorSource(this.corridor.trajectory, this.corridor.id);
    this.buildBuildings();
    this.rebuild();
    return { roads: this.roadFeatures.length, buildings: this.buildingFeatures.length };
  }

  destroy(): void {
    this.corridor.offFrameChange(this.onFrame);
    window.clearInterval(this.sensorTimer);
    for (const ds of [this.roads, this.flood, this.sensors]) void this.viewer.dataSources.remove(ds, true);
    for (const p of this.buildingPrims) this.viewer.scene.primitives.remove(p);
  }

  setVisible(layer: "roads" | "flood" | "sensors" | "buildings", on: boolean): void {
    if (layer === "buildings") {
      this.buildingsOn = on;
      this.showBuildings();
      return;
    }
    this[layer].show = on;
    if (layer === "sensors") {
      window.clearInterval(this.sensorTimer);
      if (on) {
        void this.refreshSensors();
        this.sensorTimer = window.setInterval(() => void this.refreshSensors(), 5000);
      }
    }
  }

  /**
   * At street level the splats are the street: OSM boxes next to the path would hide the real facades
   * (and footprints are often a few metres off), so only buildings further away stay as city context.
   */
  setStreetMode(on: boolean): void {
    if (on === this.streetMode) return;
    this.streetMode = on;
    this.showBuildings();
  }

  private showBuildings(): void {
    this.buildingPrims.forEach((p, i) => (p.show = this.buildingsOn && !(i === 1 && this.streetMode)));
  }

  setFloodDepth(m: number): void {
    this.floodDepth = m;
    this.buildFlood();
  }

  get sensorsSimulated(): boolean {
    return this.sensorSource?.simulated ?? true;
  }

  /**
   * Extruded OSM footprints, one batched primitive. Geometry is built once in the
   * uncalibrated corridor frame; calibration only updates modelMatrix (cheap while dragging the gizmo).
   * Bases sit at road level minus 2 m: Jakarta is flat, and a sunk base never floats.
   */
  private buildBuildings(): void {
    for (const p of this.buildingPrims) this.viewer.scene.primitives.remove(p);
    this.buildingPrims = [];
    if (!this.buildingFeatures.length) return;
    const a = this.corridor.manifest.anchor_wgs84;
    const base = corridorFrame(a, DEFAULT_CALIBRATION).worldFromLocal;
    const pts = this.corridor.trajectory.points;
    const zRoad = Math.min(...pts.map((p) => p.pos[2])) - 2;
    const path = pts.map((p) => [p.pos[0], p.pos[1]] as [number, number]);
    const groups: Cesium.GeometryInstance[][] = [[], []];
    for (const f of this.buildingFeatures) {
      const ring = f.geometry.coordinates[0];
      if (!ring || ring.length < 4) continue;
      const local = ring.slice(0, -1).map(([lon, lat]) => lonLatToLocal(a, lon, lat));
      const pos = local.map((q) => {
        const w = transformPoint(base, [q[0], q[1], zRoad]);
        return new Cesium.Cartesian3(w[0], w[1], w[2]);
      });
      const h0 = Cesium.Cartographic.fromCartesian(pos[0]).height;
      const p = f.properties;
      const c = buildingColor(p.height_m);
      const near = ringNearPath(local.map((q) => [q[0], q[1]] as [number, number]), path, NEAR_STREET_M);
      groups[near ? 1 : 0].push(new Cesium.GeometryInstance({
        geometry: new Cesium.PolygonGeometry({
          polygonHierarchy: new Cesium.PolygonHierarchy(pos),
          height: h0 + (p.min_height_m > 0 ? p.min_height_m + 2 : 0),
          extrudedHeight: h0 + p.height_m + 2,
          vertexFormat: Cesium.PerInstanceColorAppearance.VERTEX_FORMAT,
        }),
        attributes: { color: Cesium.ColorGeometryInstanceAttribute.fromColor(new Cesium.Color(c[0], c[1], c[2], 1)) },
      }));
    }
    this.buildingPrims = groups.map((g) => this.viewer.scene.primitives.add(new Cesium.Primitive({
      geometryInstances: g,
      appearance: new Cesium.PerInstanceColorAppearance({ translucent: false, closed: true }),
      shadows: Cesium.ShadowMode.DISABLED,
      asynchronous: true,
    })) as Cesium.Primitive);
    this.showBuildings();
    this.placeBuildings();
  }

  private placeBuildings(): void {
    if (!this.buildingPrims.length) return;
    const a = this.corridor.manifest.anchor_wgs84;
    const delta = Cesium.Matrix4.fromArray(mul(this.corridor.frame.worldFromLocal, corridorFrame(a, DEFAULT_CALIBRATION).localFromWorld));
    for (const p of this.buildingPrims) p.modelMatrix = delta;
  }

  private rebuild(): void {
    this.placeBuildings();
    this.buildRoads();
    this.buildFlood();
    void this.refreshSensors();
  }

  /** local ENU -> world, and the ellipsoid height of that world point. */
  private world(p: Vec3): Cesium.Cartesian3 {
    return this.corridor.toWorld(p);
  }

  private heightOf(p: Vec3): number {
    const w = transformPoint(this.corridor.frame.worldFromLocal, p);
    return ecefToGeodetic(w)[2];
  }

  private buildRoads(): void {
    const ents = this.roads.entities;
    ents.removeAll();
    const a = this.corridor.manifest.anchor_wgs84;
    const traj = this.corridor.trajectory;
    for (const f of this.roadFeatures) {
      const p = f.properties;
      if (f.geometry.type === "LineString") {
        const local = f.geometry.coordinates.map(([lon, lat]) => lonLatToLocal(a, lon, lat));
        const lifted = local.map((q) => [q[0], q[1], surfaceZ(traj, q) + 0.08] as Vec3);
        const mid = lifted[Math.floor(lifted.length / 2)];
        const color = Cesium.Color.fromCssColorString(roadColor(p.highway));
        ents.add({
          corridor: {
            positions: lifted.map((q) => this.world(q)),
            width: roadWidthM(p),
            height: this.heightOf(mid),
            material: color.withAlpha(0.28),
            cornerType: Cesium.CornerType.ROUNDED,
          },
          polyline: {
            positions: lifted.map((q) => this.world([q[0], q[1], q[2] + 0.05])),
            width: 2,
            material: p.oneway
              ? new Cesium.PolylineArrowMaterialProperty(color.withAlpha(0.9))
              : new Cesium.PolylineDashMaterialProperty({ color: color.withAlpha(0.9), dashLength: 12 }),
          },
          description: `${p.name ?? p.highway} · ${p.lanes} lane(s)${p.lanes_tagged ? "" : " (estimated)"}${p.oneway ? " · one-way" : ""}`,
        });
      } else {
        const [lon, lat] = f.geometry.coordinates;
        const q = lonLatToLocal(a, lon, lat);
        const signal = p.kind === "signal" || p.crossing === "traffic_signals";
        ents.add({
          position: this.world([q[0], q[1], surfaceZ(traj, q) + (signal ? 4.5 : 0.3)]),
          point: {
            pixelSize: signal ? 11 : 7,
            color: signal ? Cesium.Color.fromCssColorString("#ff4d4d") : Cesium.Color.WHITE,
            outlineColor: Cesium.Color.BLACK, outlineWidth: 1,
            disableDepthTestDistance: 200,
          },
          description: signal ? "Traffic signal" : `Crossing (${p.crossing ?? "unspecified"})`,
        });
      }
    }
  }

  private buildFlood(): void {
    const ents = this.flood.entities;
    ents.removeAll();
    const traj = this.corridor.trajectory;
    const half = (this.corridor.transition.clip_half_width_m ?? 18) + 12;
    const ring = bufferPath(traj, half, 4).map(([e, n]) => [e, n, 0] as Vec3);
    ring.pop();
    // water surface: road level (lowest along the path) + depth, so it reads as standing water
    const zRoad = Math.min(...traj.points.map((p) => p.pos[2]));
    const positions = ring.map(([e, n]) => this.world([e, n, zRoad + this.floodDepth]));
    ents.add({
      polygon: {
        hierarchy: new Cesium.PolygonHierarchy(positions),
        perPositionHeight: true,
        material: Cesium.Color.fromCssColorString("#2a7fd4").withAlpha(0.45),
      },
    });
    const mid = traj.position(traj.length / 2);
    ents.add({
      position: this.world([mid[0], mid[1], zRoad + this.floodDepth + 2]),
      label: {
        text: `Flood scenario: ${this.floodDepth.toFixed(2)} m (uniform depth, not a hydraulic model)`,
        font: "13px sans-serif", fillColor: Cesium.Color.WHITE, showBackground: true,
        backgroundColor: Cesium.Color.fromCssColorString("#16324f").withAlpha(0.8),
        disableDepthTestDistance: Number.POSITIVE_INFINITY, pixelOffset: new Cesium.Cartesian2(0, -10),
      },
    });
  }

  private async refreshSensors(): Promise<void> {
    if (!this.sensorSource || !this.sensors.show) return;
    let rows: SensorReading[];
    try {
      rows = await this.sensorSource.read();
    } catch (e) {
      console.warn("sensor source failed", e);
      return;
    }
    const a = this.corridor.manifest.anchor_wgs84;
    const traj = this.corridor.trajectory;
    const ents = this.sensors.entities;
    ents.removeAll();
    for (const r of rows) {
      const q = r.local ?? (r.lonLat ? lonLatToLocal(a, r.lonLat[0], r.lonLat[1]) : undefined);
      if (!q) continue;
      const base: Vec3 = [q[0], q[1], surfaceZ(traj, q)];
      const color = Cesium.Color.fromCssColorString(SENSOR_COLORS[r.kind]);
      ents.add({
        id: `sensor:${r.id}`,
        polyline: { positions: [this.world(base), this.world([base[0], base[1], base[2] + 6])], width: 2, material: color },
        position: this.world([base[0], base[1], base[2] + 6]),
        point: { pixelSize: 10, color, outlineColor: Cesium.Color.WHITE, outlineWidth: 2, disableDepthTestDistance: 300 },
        label: {
          text: `${r.simulated ? "SIMULATED · " : ""}${r.label}: ${r.value} ${r.unit}`,
          font: "12px sans-serif", fillColor: Cesium.Color.WHITE, showBackground: true,
          backgroundColor: (r.simulated ? Cesium.Color.fromCssColorString("#5a3d00") : Cesium.Color.fromCssColorString("#103a2a")).withAlpha(0.85),
          pixelOffset: new Cesium.Cartesian2(0, -18), disableDepthTestDistance: 300,
          distanceDisplayCondition: new Cesium.DistanceDisplayCondition(0, 600),
        },
      });
    }
  }
}
