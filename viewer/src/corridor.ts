/**
 * One mounted corridor: 3DGS chunk tilesets at the calibrated ENU->ECEF frame,
 * the glowing drive-path ribbon, and the clipping polygon carved into the
 * Google Photorealistic 3D Tiles.
 */
import * as Cesium from "cesium";
import {
  corridorFrame, ecefToGeodetic, geodeticToEcef, transformPoint, type CorridorFrame,
} from "./enu";
import {
  DEFAULT_CALIBRATION, DEFAULT_TRANSITION, type CalibrationOffset, type CorridorManifest,
  type TransitionSettings, type Vec3,
} from "./manifest";
import { Trajectory, bufferPath } from "./trajectory";
import { surfaceZ } from "./overlays";

const OPACITY_SHADER = `
void fragmentMain(FragmentInput fsInput, inout czm_modelMaterial material) {
  material.alpha *= u_opacity;
}`;

interface MountedChunk {
  id: string;
  tileset: Cesium.Cesium3DTileset;
  shader: Cesium.CustomShader;
  splatCount: number;
  sRange: [number, number];
}

export class Corridor {
  readonly trajectory: Trajectory;
  readonly transition: TransitionSettings;
  calibration: CalibrationOffset;
  frame: CorridorFrame;
  clipMarginM: number | null = null; // null = use the pipeline's polygon
  private chunks: MountedChunk[] = [];
  private ribbon?: Cesium.Entity;
  private underlay?: Cesium.Entity;
  private underlayPrim?: Cesium.Primitive;
  private clipEnabled = false;
  private opacity = 0;
  private frameListeners = new Set<() => void>();
  /** Display-only lift (m) on top of calibration, e.g. to sit the road on a flat map at h=0. */
  private displayUp = 0;

  constructor(
    private readonly viewer: Cesium.Viewer,
    readonly manifest: CorridorManifest,
    private readonly baseUrl: string,
    private googleTiles: Cesium.Cesium3DTileset | undefined,
  ) {
    this.trajectory = new Trajectory(manifest.trajectory_enu);
    this.transition = { ...DEFAULT_TRANSITION, ...manifest.transition };
    this.calibration = { ...DEFAULT_CALIBRATION, ...manifest.calibration_offset, ...this.storedCalibration() };
    this.frame = this.computeFrame();
  }

  private computeFrame(): CorridorFrame {
    return corridorFrame(this.manifest.anchor_wgs84, { ...this.calibration, up_m: this.calibration.up_m + this.displayUp });
  }

  /** Shift everything vertically for display without touching the stored calibration. */
  setDisplayUp(m: number): void {
    this.displayUp = m;
    this.frame = this.computeFrame();
    this.applyCalibration();
  }

  /** Median ellipsoid height of the road line with no display lift (what calibration alone gives). */
  roadEllipsoidHeight(): number {
    const hs = this.trajectory.points.map((p) => ecefToGeodetic(transformPoint(this.frame.worldFromLocal, p.pos))[2] - this.displayUp);
    hs.sort((a, b) => a - b);
    return hs[Math.floor(hs.length / 2)];
  }

  /** Swap the Google tileset in or out (map style changes); clipping follows. */
  setGoogleTiles(t: Cesium.Cesium3DTileset | undefined): void {
    if (this.googleTiles && this.googleTiles !== t) this.googleTiles.clippingPolygons = new Cesium.ClippingPolygonCollection();
    this.googleTiles = t;
    this.updateClipping();
  }

  get id(): string {
    return this.manifest.corridor_id;
  }

  async mount(): Promise<void> {
    for (const ch of this.manifest.chunks) {
      const url = new URL(ch.tileset_url, new URL(this.baseUrl, window.location.href)).href;
      const shader = new Cesium.CustomShader({
        uniforms: { u_opacity: { type: Cesium.UniformType.FLOAT, value: 0 } },
        fragmentShaderText: OPACITY_SHADER,
      });
      const tileset = await Cesium.Cesium3DTileset.fromUrl(url);
      tileset.customShader = shader;
      tileset.show = false;
      this.viewer.scene.primitives.add(tileset);
      this.chunks.push({
        id: ch.chunk_id, tileset, shader, splatCount: ch.splat_count,
        sRange: ch.s_range_m ?? [0, this.trajectory.length],
      });
    }
    this.applyCalibration();
  }

  destroy(): void {
    for (const c of this.chunks) this.viewer.scene.primitives.remove(c.tileset);
    this.chunks = [];
    if (this.ribbon) this.viewer.entities.remove(this.ribbon);
    if (this.underlay) this.viewer.entities.remove(this.underlay);
    if (this.underlayPrim) this.viewer.scene.primitives.remove(this.underlayPrim);
    if (this.googleTiles) this.googleTiles.clippingPolygons = new Cesium.ClippingPolygonCollection();
  }

  // --- frames ---------------------------------------------------------------

  toWorld(p: Vec3): Cesium.Cartesian3 {
    const w = transformPoint(this.frame.worldFromLocal, p);
    return new Cesium.Cartesian3(w[0], w[1], w[2]);
  }

  toLocal(c: Cesium.Cartesian3): Vec3 {
    return transformPoint(this.frame.localFromWorld, [c.x, c.y, c.z]);
  }

  setCalibration(c: CalibrationOffset): void {
    this.calibration = { ...c };
    this.frame = this.computeFrame();
    localStorage.setItem(this.storageKey, JSON.stringify(this.calibration));
    this.applyCalibration();
  }

  resetCalibration(): void {
    localStorage.removeItem(this.storageKey);
    this.setCalibration({ ...DEFAULT_CALIBRATION, ...this.manifest.calibration_offset });
    localStorage.removeItem(this.storageKey);
  }

  private get storageKey(): string {
    return `calibration:${this.manifest.corridor_id}`;
  }

  private storedCalibration(): Partial<CalibrationOffset> {
    try {
      return JSON.parse(localStorage.getItem(this.storageKey) ?? "{}");
    } catch {
      return {};
    }
  }

  private applyCalibration(): void {
    const m = Cesium.Matrix4.fromArray(this.frame.tilesetModelMatrix);
    for (const c of this.chunks) c.tileset.modelMatrix = m;
    this.updateRibbon();
    this.updateClipping();
    for (const cb of this.frameListeners) cb();
  }

  /** Called after every calibration change (overlays re-project through the new frame). */
  onFrameChange(cb: () => void): void {
    this.frameListeners.add(cb);
  }

  offFrameChange(cb: () => void): void {
    this.frameListeners.delete(cb);
  }

  // --- ribbon & clipping ----------------------------------------------------

  private updateRibbon(): void {
    const step = Math.max(1, Math.floor(this.trajectory.points.length / 400));
    const positions = this.trajectory.points
      .filter((_, i) => i % step === 0 || i === this.trajectory.points.length - 1)
      .map((p) => this.toWorld([p.pos[0], p.pos[1], p.pos[2] + 0.4]));
    if (!this.ribbon) {
      this.ribbon = this.viewer.entities.add({
        id: `ribbon:${this.id}`,
        polyline: {
          positions,
          width: 14,
          material: new Cesium.PolylineGlowMaterialProperty({ glowPower: 0.25, color: Cesium.Color.CYAN }),
          depthFailMaterial: new Cesium.PolylineGlowMaterialProperty({
            glowPower: 0.25, color: Cesium.Color.CYAN.withAlpha(0.45),
          }),
        },
      });
    } else if (this.ribbon.polyline) {
      this.ribbon.polyline.positions = new Cesium.ConstantProperty(positions);
    }
  }

  setRibbonVisible(v: boolean): void {
    if (this.ribbon) this.ribbon.show = v;
  }

  isRibbon(picked: unknown): boolean {
    const id = (picked as { id?: Cesium.Entity } | undefined)?.id;
    return id === this.ribbon;
  }

  /** Clipping ring in the corridor's local frame (uncalibrated ENU, z = 0). */
  private clippingRingLocal(): Vec3[] {
    const a = this.manifest.anchor_wgs84;
    let localRing: Vec3[];
    const rs = this.manifest.road_surface;
    if (this.clipMarginM === null && rs && rs.left.length >= 2) {
      // follow the measured road edges: a fixed-width cut would also remove a bridge's surroundings
      return [...rs.left, ...[...rs.right].reverse(), rs.left[0]].map(([e, n]) => [e, n, 0] as Vec3);
    }
    if (this.clipMarginM === null && this.manifest.clipping_polygon_wgs84.length >= 4) {
      // lon/lat -> uncalibrated ENU via the anchor frame; heights don't matter for clipping
      const inv = corridorFrame(a, DEFAULT_CALIBRATION).localFromWorld;
      localRing = this.manifest.clipping_polygon_wgs84.map(([lon, lat]) =>
        transformPoint(inv, geodeticToEcef(lat, lon, a.alt_m)));
      // calibration applies in the corridor frame, so go through worldFromLocal below
    } else {
      localRing = bufferPath(this.trajectory, this.clipMarginM ?? 18).map(([e, n]) => [e, n, 0] as Vec3);
    }
    return localRing;
  }

  /** Clipping ring in world space: the pipeline's polygon re-projected through calibration, or re-buffered. */
  clippingRingWorld(): Cesium.Cartesian3[] {
    return this.clippingRingLocal().map((p) => {
      const w = transformPoint(this.frame.worldFromLocal, p);
      const [lat, lon] = ecefToGeodetic(w);
      return Cesium.Cartesian3.fromDegrees(lon, lat, 0);
    });
  }

  /**
   * Opaque asphalt under the splats, filling exactly the hole cut in the Google mesh, so
   * wherever the splats are thin you see road instead of empty space.
   */
  /**
   * Asphalt strip between the measured road edges, triangulated pair-by-pair along the path so it
   * follows slopes (a single polygon over a long ramp cuts through the road), 4 cm under the surface.
   */
  private updateUnderlayStrip(rs: { left: Vec3[]; right: Vec3[] }): void {
    const n = Math.min(rs.left.length, rs.right.length);
    const pos = new Float64Array(n * 6), nrm = new Float32Array(n * 6), st = new Float32Array(n * 4);
    const idx: number[] = [];
    let along = 0;
    for (let i = 0; i < n; i++) {
      const l = rs.left[i], r = rs.right[i];
      if (i > 0) along += Math.hypot(l[0] - rs.left[i - 1][0], l[1] - rs.left[i - 1][1]);
      const width = Math.hypot(r[0] - l[0], r[1] - l[1]);
      [l, r].forEach((p, k) => {
        const w = this.toWorld([p[0], p[1], p[2] - 0.04]);
        const up = Cesium.Ellipsoid.WGS84.geodeticSurfaceNormal(w, new Cesium.Cartesian3());
        pos.set([w.x, w.y, w.z], (2 * i + k) * 3);
        nrm.set([up.x, up.y, up.z], (2 * i + k) * 3);
        st.set([k ? width / 3 : 0, along / 3], (2 * i + k) * 2);
      });
      if (i < n - 1) idx.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 1, 2 * i + 3, 2 * i + 2);
    }
    const geometry = new Cesium.Geometry({
      attributes: {
        position: new Cesium.GeometryAttribute({ componentDatatype: Cesium.ComponentDatatype.DOUBLE, componentsPerAttribute: 3, values: pos }),
        normal: new Cesium.GeometryAttribute({ componentDatatype: Cesium.ComponentDatatype.FLOAT, componentsPerAttribute: 3, values: nrm }),
        st: new Cesium.GeometryAttribute({ componentDatatype: Cesium.ComponentDatatype.FLOAT, componentsPerAttribute: 2, values: st }),
      } as unknown as Cesium.GeometryAttributes,
      indices: new Uint32Array(idx),
      primitiveType: Cesium.PrimitiveType.TRIANGLES,
      boundingSphere: Cesium.BoundingSphere.fromVertices(Array.from(pos)),
    });
    if (this.underlayPrim) this.viewer.scene.primitives.remove(this.underlayPrim);
    this.underlayPrim = this.viewer.scene.primitives.add(new Cesium.Primitive({
      geometryInstances: new Cesium.GeometryInstance({ geometry, id: `underlay:${this.id}` }),
      appearance: new Cesium.MaterialAppearance({
        material: Cesium.Material.fromType("Image", { image: asphaltTexture(), repeat: new Cesium.Cartesian2(1, 1) }),
        materialSupport: Cesium.MaterialAppearance.MaterialSupport.TEXTURED,
        faceForward: true, closed: false,
      }),
      asynchronous: false,
    }));
    this.underlayPrim!.show = this.clipEnabled;
  }

  private updateUnderlay(): void {
    if (this.manifest.road_surface && this.manifest.road_surface.left.length >= 2) {
      this.updateUnderlayStrip(this.manifest.road_surface);
      return;
    }
    const ring = this.clippingRingLocal().map(([e, n]) => [e, n, surfaceZ(this.trajectory, [e, n, 0]) - 0.04] as Vec3);
    ring.pop();
    const xs = ring.map((p) => p[0]), ys = ring.map((p) => p[1]);
    const repeat = new Cesium.Cartesian2((Math.max(...xs) - Math.min(...xs)) / 3, (Math.max(...ys) - Math.min(...ys)) / 3);
    const hierarchy = new Cesium.PolygonHierarchy(ring.map((p) => this.toWorld(p)));
    if (!this.underlay) {
      this.underlay = this.viewer.entities.add({
        id: `underlay:${this.id}`,
        show: this.clipEnabled,
        polygon: {
          hierarchy, perPositionHeight: true,
          material: new Cesium.ImageMaterialProperty({ image: asphaltTexture(), repeat }),
        },
      });
    } else if (this.underlay.polygon) {
      this.underlay.polygon.hierarchy = new Cesium.ConstantProperty(hierarchy);
      this.underlay.polygon.material = new Cesium.ImageMaterialProperty({ image: asphaltTexture(), repeat });
    }
  }

  private updateClipping(): void {
    this.updateUnderlay();
    if (!this.googleTiles) return;
    const ring = this.clippingRingWorld();
    ring.pop(); // ClippingPolygon rings are implicitly closed
    this.googleTiles.clippingPolygons = new Cesium.ClippingPolygonCollection({
      polygons: [new Cesium.ClippingPolygon({ positions: ring })],
      enabled: this.clipEnabled,
    });
  }

  setClipMargin(m: number | null): void {
    this.clipMarginM = m;
    this.updateClipping();
  }

  setClipEnabled(on: boolean): void {
    this.clipEnabled = on;
    if (this.underlay) this.underlay.show = on;
    if (this.underlayPrim) this.underlayPrim.show = on;
    if (this.googleTiles?.clippingPolygons) this.googleTiles.clippingPolygons.enabled = on;
  }

  get clipping(): boolean {
    return this.clipEnabled;
  }

  // --- splats ---------------------------------------------------------------

  setSplatOpacity(opacity: number, visible: boolean): void {
    this.opacity = opacity;
    for (const c of this.chunks) {
      c.tileset.show = visible;
      c.shader.setUniform("u_opacity", opacity);
    }
  }

  get splatOpacity(): number {
    return this.opacity;
  }

  /** Chunks whose span is within `radius` of arc length s (all when s is undefined). */
  activeChunks(s?: number, radius = 60): MountedChunk[] {
    return this.chunks.filter((c) => s === undefined || (s >= c.sRange[0] - radius && s <= c.sRange[1] + radius));
  }

  loadedSplats(): number {
    return this.chunks.filter((c) => c.tileset.show && c.tileset.tilesLoaded).reduce((n, c) => n + c.splatCount, 0);
  }

  splatTilesets(): Cesium.Cesium3DTileset[] {
    return this.chunks.map((c) => c.tileset);
  }

  /** Bounding sphere of the drive path in world space (for overview flights). */
  boundingSphere(): Cesium.BoundingSphere {
    return Cesium.BoundingSphere.fromPoints(this.trajectory.points.map((p) => this.toWorld(p.pos)));
  }
}

let asphaltCanvas: HTMLCanvasElement | undefined;

/** Seamless grey asphalt grain (3 m tile), generated once. */
function asphaltTexture(): HTMLCanvasElement {
  if (asphaltCanvas) return asphaltCanvas;
  const n = 128;
  const c = document.createElement("canvas");
  c.width = c.height = n;
  const ctx = c.getContext("2d")!;
  const img = ctx.createImageData(n, n);
  let seed = 12345;
  const rnd = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 4294967296);
  for (let i = 0; i < n * n; i++) {
    const v = 72 + rnd() * 26 + (rnd() < 0.02 ? 30 : 0);
    img.data.set([v, v + 2, v + 6, 255], i * 4);
  }
  ctx.putImageData(img, 0, 0);
  return (asphaltCanvas = c);
}
