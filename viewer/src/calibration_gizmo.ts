/** Alignment Calibration Gizmo (key C): live 6-DOF + scale + clip-margin sliders. */
import type { CalibrationOffset } from "./manifest";

interface SliderSpec {
  key: keyof CalibrationOffset | "clip_margin_m";
  label: string;
  min: number;
  max: number;
  step: number;
}

const SLIDERS: SliderSpec[] = [
  { key: "east_m", label: "East (m)", min: -25, max: 25, step: 0.05 },
  { key: "north_m", label: "North (m)", min: -25, max: 25, step: 0.05 },
  { key: "up_m", label: "Up (m)", min: -25, max: 25, step: 0.05 },
  { key: "heading_deg", label: "Heading (°)", min: -15, max: 15, step: 0.05 },
  { key: "pitch_deg", label: "Pitch (°)", min: -15, max: 15, step: 0.05 },
  { key: "roll_deg", label: "Roll (°)", min: -15, max: 15, step: 0.05 },
  { key: "scale", label: "Scale", min: 0.9, max: 1.1, step: 0.001 },
  { key: "clip_margin_m", label: "Clip margin (m)", min: 5, max: 35, step: 0.5 },
];

export interface GizmoCallbacks {
  onChange(c: CalibrationOffset): void;
  onClipMargin(m: number): void;
  onSnapToGround(): Promise<number | null>;
  onReset(): void;
}

export class CalibrationGizmo {
  private readonly root: HTMLElement;
  private inputs = new Map<string, { range: HTMLInputElement; num: HTMLInputElement }>();
  private value: CalibrationOffset;
  private clipMargin = 18;
  private status: HTMLElement;

  constructor(parent: HTMLElement, initial: CalibrationOffset, private readonly cb: GizmoCallbacks) {
    this.value = { ...initial };
    this.root = document.createElement("div");
    this.root.className = "panel gizmo hidden";
    this.root.innerHTML = `<h3>Calibration <small>(C to toggle)</small></h3>`;
    for (const s of SLIDERS) {
      const row = document.createElement("label");
      row.className = "slider-row";
      const range = Object.assign(document.createElement("input"), {
        type: "range", min: String(s.min), max: String(s.max), step: String(s.step),
      });
      const num = Object.assign(document.createElement("input"), {
        type: "number", min: String(s.min), max: String(s.max), step: String(s.step),
      });
      const set = (v: number) => this.set(s.key, v);
      range.addEventListener("input", () => set(Number(range.value)));
      num.addEventListener("change", () => set(Number(num.value)));
      row.append(Object.assign(document.createElement("span"), { textContent: s.label }), range, num);
      this.root.append(row);
      this.inputs.set(s.key, { range, num });
    }
    const buttons = document.createElement("div");
    buttons.className = "buttons";
    const btn = (label: string, fn: () => void) => {
      const b = Object.assign(document.createElement("button"), { textContent: label });
      b.addEventListener("click", fn);
      buttons.append(b);
    };
    btn("Copy Calibrated JSON", () => void this.copy());
    btn("Snap to ground", () => void this.snap());
    btn("Reset", () => this.cb.onReset());
    this.status = Object.assign(document.createElement("div"), { className: "status" });
    this.root.append(buttons, this.status);
    parent.append(this.root);
    this.sync();
  }

  get visible(): boolean {
    return !this.root.classList.contains("hidden");
  }

  toggle(): void {
    this.root.classList.toggle("hidden");
  }

  load(c: CalibrationOffset, clipMargin: number): void {
    this.value = { ...c };
    this.clipMargin = clipMargin;
    this.sync();
  }

  private set(key: SliderSpec["key"], v: number): void {
    if (!Number.isFinite(v)) return;
    if (key === "clip_margin_m") {
      this.clipMargin = v;
      this.cb.onClipMargin(v);
    } else {
      this.value = { ...this.value, [key]: v };
      this.cb.onChange(this.value);
    }
    this.sync();
  }

  private sync(): void {
    for (const s of SLIDERS) {
      const v = s.key === "clip_margin_m" ? this.clipMargin : this.value[s.key];
      const io = this.inputs.get(s.key)!;
      io.range.value = String(v);
      io.num.value = String(Number(v.toFixed(3)));
    }
  }

  private async copy(): Promise<void> {
    const text = JSON.stringify({ calibration_offset: this.value }, null, 2);
    try {
      await navigator.clipboard.writeText(text);
      this.status.textContent = "Copied. Paste into corridor_manifest.json.";
    } catch {
      this.status.textContent = text;
    }
  }

  private async snap(): Promise<void> {
    this.status.textContent = "Sampling ground height…";
    const up = await this.cb.onSnapToGround();
    if (up === null) {
      this.status.textContent = "No ground height available here.";
      return;
    }
    this.set("up_m", Number(up.toFixed(2)));
    this.status.textContent = `Up set to ${up.toFixed(2)} m from 3D Tiles ground.`;
  }
}
