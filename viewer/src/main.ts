import "cesium/Build/Cesium/Widgets/widgets.css";
import "./style.css";
import * as Cesium from "cesium";
import { BENCH_SPEED_MPS, benchRequested, gpuName, report, summarize } from "./bench_stats";
import { CalibrationGizmo } from "./calibration_gizmo";
import { Corridor } from "./corridor";
import { directionFromHeadingPitch, headingOf, transformPoint, transformVector } from "./enu";
import { hermiteFlyPath, type FlyPath } from "./hermite";
import { FpsMeter, Hud } from "./hud";
import { loadIndex, loadManifest, type CorridorIndexEntry, type Vec3 } from "./manifest";
import { StreetNavigator } from "./navigation";
import { LiveJsonSensorSource, OverlayLayers } from "./overlays";
import { DEFAULT_TRANSITION_CONFIG, TransitionController } from "./transition_controller";

const GOOGLE_KEY = import.meta.env.VITE_GOOGLE_MAPS_API_KEY as string | undefined;
const ION_TOKEN = import.meta.env.VITE_CESIUM_ION_TOKEN as string | undefined;
const CORRIDORS_BASE = `${import.meta.env.BASE_URL}corridors`;
const FLY_IN_SECONDS = 3.0;
const JAKARTA = Cesium.Cartesian3.fromDegrees(106.8272, -6.1754, 3500);

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

function median(xs: number[]): number {
  const s = [...xs].sort((a, b) => a - b);
  return s.length % 2 ? s[s.length >> 1] : (s[s.length / 2 - 1] + s[s.length / 2]) / 2;
}

function banner(text: string | null): void {
  const el = $("banner");
  el.textContent = text ?? "";
  el.classList.toggle("hidden", !text);
}

export type MapStyle = "clean" | "dark" | "satellite" | "osm";
const STYLE_KEY = "mapStyle";

/**
 * Flat basemaps, all keyless. Clean/Dark are Esri's Light/Dark Gray Canvas (attribution required;
 * fine for demos, production use needs an ArcGIS account). CARTO now watermarks tiles without a key.
 */
function basemap(style: Exclude<MapStyle, "satellite">): Cesium.ImageryLayer {
  if (style === "osm")
    return new Cesium.ImageryLayer(new Cesium.OpenStreetMapImageryProvider({ url: "https://tile.openstreetmap.org/", maximumLevel: 19 }));
  const canvas = style === "dark" ? "World_Dark_Gray_Base" : "World_Light_Gray_Base";
  return new Cesium.ImageryLayer(new Cesium.UrlTemplateImageryProvider({
    url: `https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/${canvas}/MapServer/tile/{z}/{y}/{x}`,
    maximumLevel: 16,
    credit: new Cesium.Credit("Esri, HERE, Garmin, © OpenStreetMap contributors", true),
  }));
}

function googleFailure(e: unknown): string {
  // Cesium rejects with a RequestErrorEvent (statusCode, no message) for HTTP errors
  const status = (e as { statusCode?: number }).statusCode;
  if (status === 429)
    return "HTTP 429: the key's Map Tiles quota or rate limit is used up (each load costs one root request; it resets, or raise it in Google Cloud console)";
  return status ? `HTTP ${status}` : (e as Error).message ?? String(e);
}

function createViewer(): Cesium.Viewer {
  if (ION_TOKEN) Cesium.Ion.defaultAccessToken = ION_TOKEN;
  const viewer = new Cesium.Viewer("cesiumContainer", {
    baseLayer: false,
    baseLayerPicker: false, geocoder: false, timeline: false, animation: false, homeButton: false,
    sceneModePicker: false, navigationHelpButton: false, fullscreenButton: false, infoBox: false,
    selectionIndicator: false,
  });
  viewer.scene.camera.setView({ destination: JAKARTA });
  return viewer;
}

class App {
  corridor?: Corridor;
  private readonly controller = new TransitionController(DEFAULT_TRANSITION_CONFIG);
  private readonly nav: StreetNavigator;
  private readonly fps = new FpsMeter();
  private readonly hud: Hud;
  private gizmo?: CalibrationGizmo;
  private overlays?: OverlayLayers;
  private fly?: { path: FlyPath; t: number; s: number; dir0: Vec3; dir1: Vec3 };
  private lastTick = performance.now();
  private loading = false;

  /** Loaded lazily the first time Satellite is picked: every load costs one Google root request. */
  private googleTiles?: Cesium.Cesium3DTileset;
  style: MapStyle = "clean";

  /** The Google tileset only while the Satellite style is active. */
  get google(): Cesium.Cesium3DTileset | undefined {
    return this.style === "satellite" ? this.googleTiles : undefined;
  }

  constructor(private readonly viewer: Cesium.Viewer) {
    this.nav = new StreetNavigator(viewer);
    this.hud = new Hud($("ui"), this.fps);
    viewer.scene.preUpdate.addEventListener(() => this.tick());
    this.bindUi();
  }

  private bindUi(): void {
    $("enterStreet").addEventListener("click", () => this.flyIn(0));
    $("exitStreet").addEventListener("click", () => this.exitStreet());
    $("freeRoam").addEventListener("click", () => this.toggleFreeRoam());
    $("driveCar").addEventListener("click", () => this.toggleDrive());
    $("calib").addEventListener("click", () => this.gizmo?.toggle());
    $("copyMetrics").addEventListener("click", () => void this.copyMetrics());
    $<HTMLSelectElement>("mapStyle").addEventListener("change", (e) =>
      void this.setStyle((e.target as HTMLSelectElement).value as MapStyle));
    $<HTMLSelectElement>("corridorSelect").addEventListener("change", (e) =>
      void this.select((e.target as HTMLSelectElement).value));
    const layer = (id: string, name: "roads" | "flood" | "sensors" | "buildings") =>
      $<HTMLInputElement>(id).addEventListener("change", (e) => {
        const on = (e.target as HTMLInputElement).checked;
        this.overlays?.setVisible(name, on);
        if (name === "flood") $<HTMLInputElement>("floodDepth").disabled = !on;
      });
    layer("layerBuildings", "buildings");
    layer("layerRoads", "roads");
    layer("layerFlood", "flood");
    layer("layerSensors", "sensors");
    $<HTMLInputElement>("floodDepth").addEventListener("input", (e) => {
      const d = Number((e.target as HTMLInputElement).value);
      $("floodDepthLabel").textContent = `${d.toFixed(2)} m`;
      this.overlays?.setFloodDepth(d);
    });
    const scrub = $<HTMLInputElement>("scrubber");
    scrub.addEventListener("input", () => {
      if (this.nav.active && this.nav.mode === "rail") this.nav.s = Number(scrub.value);
    });
    window.addEventListener("keydown", (e) => {
      if ((e.target as HTMLElement)?.tagName === "INPUT") return;
      const k = e.key.toLowerCase();
      if (k === "c") this.gizmo?.toggle();
      else if (k === "escape") this.exitStreet();
      else if (k === "g") this.toggleFreeRoam();
      else if (k === "v") this.toggleDrive();
    });
    const handler = new Cesium.ScreenSpaceEventHandler(this.viewer.scene.canvas);
    handler.setInputAction((ev: Cesium.ScreenSpaceEventHandler.PositionedEvent) => {
      if (!this.corridor || this.nav.active || this.fly) return;
      const picked = this.viewer.scene.pick(ev.position);
      if (!this.corridor.isRibbon(picked)) return;
      const world = this.viewer.scene.pickPosition(ev.position);
      const s = world ? this.corridor.trajectory.project(this.corridor.toLocal(world)).s : 0;
      this.flyIn(s);
    }, Cesium.ScreenSpaceEventType.LEFT_CLICK);
  }

  /**
   * Map style. Satellite = Google Photorealistic 3D Tiles (true ground height, clipping).
   * Flat styles draw the globe at ellipsoid height 0, about 27 m below Jakarta's real ground,
   * so the corridor gets a display-only lift that puts its road just above the map.
   */
  async setStyle(style: MapStyle): Promise<void> {
    const v = this.viewer;
    if (style === "satellite" && !this.googleTiles) {
      if (!GOOGLE_KEY) {
        banner("Satellite 3D needs VITE_GOOGLE_MAPS_API_KEY in viewer/.env.");
        style = "clean";
      } else {
        try {
          this.googleTiles = await Cesium.createGooglePhotorealistic3DTileset({ key: GOOGLE_KEY });
          v.scene.primitives.add(this.googleTiles);
        } catch (e) {
          banner(`Google Photorealistic 3D Tiles failed to load (${googleFailure(e)}). Using the clean map.`);
          style = "clean";
        }
      }
    }
    this.style = style;
    localStorage.setItem(STYLE_KEY, style);
    $<HTMLSelectElement>("mapStyle").value = style;
    v.imageryLayers.removeAll();
    if (style !== "satellite") v.imageryLayers.add(basemap(style));
    if (this.googleTiles) this.googleTiles.show = style === "satellite";
    v.scene.globe.show = style !== "satellite";
    v.scene.globe.baseColor = Cesium.Color.fromCssColorString(style === "dark" ? "#1d2126" : "#eef0f2");
    v.scene.backgroundColor = Cesium.Color.fromCssColorString(style === "dark" ? "#0e1013" : "#dfe6ee");
    document.body.dataset.mapStyle = style;
    if (style === "satellite") banner(null);
    this.applyStyleToCorridor();
  }

  private applyStyleToCorridor(): void {
    const c = this.corridor;
    if (!c) return;
    c.setGoogleTiles(this.google);
    c.setDisplayUp(this.google ? 0 : 0.3 - c.roadEllipsoidHeight());
  }

  async init(): Promise<void> {
    let entries: CorridorIndexEntry[] = [];
    try {
      entries = await loadIndex(CORRIDORS_BASE);
    } catch {
      banner("No corridors found. Run `python -m pipeline.cli demo` or the pipeline to create viewer/public/corridors.");
      return;
    }
    const sel = $<HTMLSelectElement>("corridorSelect");
    sel.innerHTML = entries.map((e) => `<option value="${e.id}">${e.display_name} [${e.camera_type === "equirectangular_360" ? "360" : "regular"}]</option>`).join("");
    const wanted = new URLSearchParams(location.search).get("corridor");
    const first = entries.find((e) => e.id === wanted) ?? entries[0];
    if (first) {
      sel.value = first.id;
      await this.select(first.id, entries);
    }
  }

  private entries?: CorridorIndexEntry[];

  async select(id: string, entries?: CorridorIndexEntry[]): Promise<void> {
    if (this.loading) return;
    this.loading = true;
    try {
      this.entries = entries ?? this.entries ?? (await loadIndex(CORRIDORS_BASE));
      const entry = this.entries.find((e) => e.id === id);
      if (!entry) throw new Error(`unknown corridor ${id}`);
      if (this.nav.active) this.exitStreet(false);
      this.overlays?.destroy();
      this.overlays = undefined;
      this.corridor?.destroy();
      const manifestUrl = `${CORRIDORS_BASE}/${entry.manifest_url}`;
      const manifest = await loadManifest(manifestUrl);
      const corridor = new Corridor(this.viewer, manifest, manifestUrl, this.google);
      await corridor.mount();
      this.corridor = corridor;
      this.applyStyleToCorridor();
      await this.mountOverlays(corridor, manifestUrl);
      this.setupGizmo(corridor);
      const scrub = $<HTMLInputElement>("scrubber");
      scrub.max = String(corridor.trajectory.length);
      this.overview();
      history.replaceState(null, "", `?corridor=${encodeURIComponent(id)}`);
    } catch (e) {
      banner(`Failed to load corridor: ${(e as Error).message}`);
      console.error(e);
    } finally {
      this.loading = false;
    }
  }

  private async mountOverlays(c: Corridor, manifestUrl: string): Promise<void> {
    const overlays = new OverlayLayers(this.viewer, c, manifestUrl);
    // live feed: ?sensors=<url> or manifest.overlays.sensors; otherwise simulated placeholders
    const live = new URLSearchParams(location.search).get("sensors") ?? c.manifest.overlays?.sensors;
    const source = live ? new LiveJsonSensorSource("live", new URL(live, new URL(manifestUrl, location.href)).href) : undefined;
    const { roads, buildings } = await overlays.load(source);
    this.overlays = overlays;
    const roadsBox = $<HTMLInputElement>("layerRoads");
    roadsBox.disabled = roads === 0;
    $("roadsNote").textContent = roads ? `(${roads}, OSM)` : "(none: run pipeline overlays)";
    $<HTMLInputElement>("layerBuildings").disabled = buildings === 0;
    $("buildingsNote").textContent = buildings ? `(${buildings}, OSM)` : "(none: run pipeline overlays)";
    $("sensorsNote").textContent = overlays.sensorsSimulated ? "(SIMULATED)" : "(live)";
    $("sensorsNote").className = overlays.sensorsSimulated ? "muted sim" : "muted";
    for (const [id, name] of [["layerBuildings", "buildings"], ["layerRoads", "roads"], ["layerFlood", "flood"], ["layerSensors", "sensors"]] as const)
      overlays.setVisible(name, $<HTMLInputElement>(id).checked && !$<HTMLInputElement>(id).disabled);
    overlays.setFloodDepth(Number($<HTMLInputElement>("floodDepth").value));
  }

  private setupGizmo(c: Corridor): void {
    const margin = () => this.corridor?.manifest.transition.clip_half_width_m ?? 18;
    this.gizmo ??= new CalibrationGizmo($("ui"), c.calibration, {
      onChange: (v) => this.corridor?.setCalibration(v),
      onClipMargin: (m) => this.corridor?.setClipMargin(m),
      onReset: () => {
        const cur = this.corridor;
        if (!cur) return;
        cur.resetCalibration();
        cur.setClipMargin(null);
        this.gizmo?.load(cur.calibration, margin());
      },
      onSnapToGround: () => this.snapToGround(),
    });
    this.gizmo.load(c.calibration, margin());
  }

  /**
   * Median offset between the 3D-Tiles ground and the corridor's road line; returns the new up_m.
   * Samples just outside the clipping polygon on both sides: inside it the Google mesh is cut away,
   * and toggling ClippingPolygonCollection.enabled does not restore it for height picking.
   * The median rejects hits on buildings and vehicles.
   */
  private async snapToGround(): Promise<number | null> {
    const c = this.corridor;
    if (!c) return null;
    const pts = c.trajectory.points.filter((_, i, a) => i % Math.max(1, Math.floor(a.length / 25)) === 0);
    const half = c.clipMarginM ?? c.transition.clip_half_width_m ?? 18;
    const probes: { carto: Cesium.Cartographic; road: number }[] = [];
    for (const p of pts) {
      const road = Cesium.Cartographic.fromCartesian(c.toWorld(p.pos)).height;
      const [fe, fn] = p.forward;
      for (const d of [half + 3, half + 8, -(half + 3), -(half + 8)]) {
        const q: Vec3 = [p.pos[0] + fn * d, p.pos[1] - fe * d, p.pos[2]];
        probes.push({ carto: Cesium.Cartographic.fromCartesian(c.toWorld(q)), road });
      }
    }
    if (!this.google) {
      banner("Snap to ground needs the Satellite 3D map style (it matches the Google ground).");
      return null;
    }
    const sampled = await this.viewer.scene.sampleHeightMostDetailed(probes.map((p) => p.carto.clone()), c.splatTilesets());
    const diffs = sampled.map((k, i) => (k?.height ?? NaN) - probes[i].road).filter(Number.isFinite);
    if (diffs.length < 4) return null;
    return c.calibration.up_m + median(diffs);
  }

  private overview(): void {
    const c = this.corridor;
    if (!c) return;
    const fwd = c.trajectory.forward(c.trajectory.length / 2);
    const heading = Cesium.Math.toRadians(headingOf(fwd) + c.calibration.heading_deg);
    const sphere = c.boundingSphere();
    this.viewer.camera.flyToBoundingSphere(sphere, {
      offset: new Cesium.HeadingPitchRange(heading, Cesium.Math.toRadians(-45), Math.max(300 / Math.sin(Math.PI / 4), sphere.radius * 2.5)),
      duration: 2.5,
    });
  }

  // --- street entry / exit --------------------------------------------------

  flyIn(s: number): void {
    const c = this.corridor;
    if (!c || this.fly) return;
    if (this.nav.active) {
      this.nav.s = s;
      return;
    }
    const cam = this.viewer.camera;
    const start = c.toLocal(cam.positionWC);
    const p = c.trajectory.position(s);
    const end: Vec3 = [p[0], p[1], p[2] + c.transition.street_eye_height_m];
    const fwd = c.trajectory.forward(s);
    const dirWorld = cam.directionWC;
    const inv = c.frame.localFromWorld;
    const dir0 = transformVector(inv, [dirWorld.x, dirWorld.y, dirWorld.z]);
    const dir1 = directionFromHeadingPitch(headingOf(fwd), -3);
    this.fly = { path: hermiteFlyPath(start, end, fwd, FLY_IN_SECONDS), t: 0, s, dir0, dir1 };
    this.viewer.scene.screenSpaceCameraController.enableInputs = false;
  }

  private stepFly(dt: number): void {
    const c = this.corridor!;
    const f = this.fly!;
    f.t += dt;
    const { pos, blend } = f.path.sample(f.t);
    const n = (v: Vec3) => { const l = Math.hypot(...v) || 1; return v.map((x) => x / l) as Vec3; };
    const a = n(f.dir0);
    const dir = n([0, 1, 2].map((k) => a[k] * (1 - blend) + f.dir1[k] * blend) as Vec3);
    const right = n([dir[1], -dir[0], 0]);
    const up: Vec3 = [right[1] * dir[2] - right[2] * dir[1], right[2] * dir[0] - right[0] * dir[2], right[0] * dir[1] - right[1] * dir[0]];
    const toW = (v: Vec3) => Cesium.Cartesian3.normalize(new Cesium.Cartesian3(...transformVector(c.frame.worldFromLocal, v)), new Cesium.Cartesian3());
    const w = transformPoint(c.frame.worldFromLocal, pos);
    this.viewer.camera.setView({
      destination: new Cesium.Cartesian3(...w),
      orientation: { direction: toW(dir), up: toW(up) },
    });
    if (f.t >= f.path.duration) {
      this.fly = undefined;
      this.controller.enterStreet();
      this.nav.attach(c, f.s);
    }
  }

  exitStreet(flyOut = true): void {
    if (!this.nav.active && !this.fly) return;
    const c = this.corridor;
    this.fly = undefined;
    this.nav.detach();
    this.nav.setMode("rail");
    this.controller.exitStreet();
    if (flyOut && c) {
      const eye = this.nav.eyeLocal();
      const fwd = c.trajectory.forward(this.nav.s);
      const target = c.toWorld(eye);
      this.viewer.camera.flyToBoundingSphere(new Cesium.BoundingSphere(target, 1), {
        offset: new Cesium.HeadingPitchRange(
          Cesium.Math.toRadians(headingOf(fwd) + c.calibration.heading_deg), Cesium.Math.toRadians(-35), 260),
        duration: 2.5,
      });
    }
  }

  private toggleDrive(): void {
    if (!this.nav.active) return;
    const drive = this.nav.mode !== "drive";
    this.nav.setMode(drive ? "drive" : "rail");
    this.controller.setFreeRoam(drive); // keep the controller from treating chase-cam height as an exit
  }

  private toggleFreeRoam(): void {
    if (!this.nav.active) return;
    const free = this.nav.mode !== "free";
    this.nav.setMode(free ? "free" : "rail");
    this.controller.setFreeRoam(free);
  }

  private async copyMetrics(): Promise<void> {
    const c = this.corridor;
    if (!c) return;
    const text = JSON.stringify({ [c.id]: { median_fps: this.hud.medianRailFps() } }, null, 2);
    try {
      await navigator.clipboard.writeText(text);
      banner("Copied viewer metrics; merge into reports/viewer_metrics.json.");
    } catch {
      banner(text);
    }
    setTimeout(() => banner(null), 4000);
  }

  /**
   * Street-drive benchmark, the same protocol as bench.html (PlayCanvas): rail camera from s=0 to the
   * end at BENCH_SPEED_MPS after a 3 s warm-up. Overlays are hidden so only the splats and the map draw.
   * Run from the console or a harness: `await app.bench()`.
   */
  async bench(): Promise<ReturnType<typeof summarize>> {
    const c = this.corridor;
    if (!c) throw new Error("no corridor");
    for (const name of ["buildings", "roads", "flood", "sensors"] as const) this.overlays?.setVisible(name, false);
    if (!this.nav.active) {
      this.flyIn(0);
      while (!this.nav.active) await new Promise((r) => setTimeout(r, 100));
    }
    this.nav.setMode("rail");
    this.nav.s = 0;
    await new Promise((r) => setTimeout(r, 3000));
    const frames: number[] = [];
    let last = performance.now();
    await new Promise<void>((done) => {
      const remove = this.viewer.scene.postRender.addEventListener(() => {
        const now = performance.now();
        frames.push(now - last);
        last = now;
        this.nav.s += (BENCH_SPEED_MPS * frames[frames.length - 1]) / 1000;
        if (this.nav.s >= c.trajectory.length) { remove(); done(); }
      });
    });
    const canvas = this.viewer.scene.canvas;
    return summarize(frames, { engine: "cesium", device: "webgl2", width: canvas.width, height: canvas.height,
                               splats: c.loadedSplats(), style: this.style, gpu: gpuName() });
  }

  // --- frame loop -------------------------------------------------------------

  private tick(): void {
    const now = performance.now();
    const dt = Math.min(0.1, (now - this.lastTick) / 1000);
    this.lastTick = now;
    this.fps.tick();
    const c = this.corridor;
    if (!c) return;

    if (this.fly) this.stepFly(dt);
    else this.nav.tick(dt);

    const local = c.toLocal(this.viewer.camera.positionWC);
    const pr = c.trajectory.project(local);
    const h = local[2] - pr.closest[2];
    const out = this.controller.update(h, pr.distance);

    if (out.changed && !this.fly) {
      if (this.controller.inStreet && !this.nav.active) this.nav.attach(c, pr.s);
      else if (!this.controller.inStreet && this.nav.active) this.nav.detach();
    }
    c.setSplatOpacity(out.splatOpacity, out.splatVisible);
    c.setClipEnabled(out.googleTilesClipEnabled);
    c.setRibbonVisible(!this.nav.active);

    const street = this.nav.active;
    this.overlays?.setStreetMode(street);
    $<HTMLButtonElement>("exitStreet").disabled = !street;
    $<HTMLButtonElement>("freeRoam").disabled = !street;
    $("freeRoam").classList.toggle("on", street && this.nav.mode === "free");
    $<HTMLButtonElement>("driveCar").disabled = !street;
    $("driveCar").classList.toggle("on", street && this.nav.mode === "drive");
    $("scrubberPanel").classList.toggle("hidden", !street || this.nav.mode !== "rail");
    if (street && this.nav.mode === "rail") $<HTMLInputElement>("scrubber").value = String(this.nav.s);

    const sNow = street ? (this.nav.mode === "rail" ? this.nav.s : pr.s) : null;
    this.hud.update({
      corridorId: c.id,
      trackType: c.manifest.camera_type,
      state: this.fly ? "FLY_IN" : out.state,
      altitudeM: h,
      distanceM: pr.distance,
      sM: sNow,
      lengthM: c.trajectory.length,
      chunks: c.activeChunks(sNow ?? undefined).map((x) => x.id),
      splats: c.loadedSplats(),
      clip: c.clipping,
      opacity: c.splatOpacity,
      warning: this.nav.mode === "drive" && this.nav.car.state?.scraping
        ? "Edge of the reconstructed strip"
        : this.nav.offAxisWarning ? "Regular capture: little data behind the camera" : undefined,
      speedKmh: this.nav.active && this.nav.mode === "drive" ? this.nav.car.speedKmh : undefined,
    });
  }
}

const viewer = createViewer();
const app = new App(viewer);
const saved = localStorage.getItem(STYLE_KEY) as MapStyle | null;
await app.setStyle(saved && ["clean", "dark", "satellite", "osm"].includes(saved) ? saved : "clean");
await app.init();
(window as unknown as { app: App }).app = app;
if (benchRequested) {
  // let tiles stream in, then drive the path (same protocol as bench.html?run=1)
  setTimeout(async () => {
    while (!app.corridor) await new Promise((r) => setTimeout(r, 250));
    const r = await app.bench(); (window as unknown as { __bench: unknown }).__bench = r; await report(r); }, 6000);
}
