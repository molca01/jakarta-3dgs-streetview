"""Build a self-contained Colab job that runs NVIDIA Difix (single-step diffusion repair of 3DGS renders)
on the renders written by scripts/difix_views.py + viewer/bench.html.

    .venv/Scripts/python.exe colab/difix_job.py --dir work/jakarta_360_test/difix
    -> work/colab/difix_<corridor>_data<N>.py  (image shards, each < 500 kB: run them first on one kept-alive runtime)
    -> work/colab/difix_<corridor>_run.py      (installs Difix and repairs everything in /content/difix_data)

The job prints each repaired image as base64 between ==IMG <name>== / ==END== markers (Hive's colab_run
returns the log, not files), and also writes them to outputs/. colab/difix_fetch.py decodes the log.

Difix (nv-tlabs/Difix3D, model nvidia/difix_ref) is released for research use: fine for a feasibility
test and proposal visuals; check the licence before using it in a delivered product.
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

import cv2

JOB = r'''
import base64, io, json, os, subprocess, sys, time
t0 = time.time()
def sh(c):
    print("+", c, flush=True)
    subprocess.run(c, shell=True, check=True)
if not os.path.isdir("Difix3D"):
    sh("git clone -q --depth 1 https://github.com/nv-tlabs/Difix3D")
reqs = [l.strip() for l in open("Difix3D/requirements.txt") if l.strip() and not l.startswith("#")]
skip = ("torch", "xformers", "nerfstudio", "gsplat", "tensorboard", "wandb", "vision_aided_loss", "clean-fid", "lpips")
keep = [r for r in reqs if not r.lower().startswith(skip)]
sh("pip install -q " + " ".join(f'"{r}"' for r in keep))
sys.path.insert(0, "Difix3D/src")
import torch
from PIL import Image
from pipeline_difix import DifixPipeline
print("torch", torch.__version__, "gpu", torch.cuda.get_device_name(0), flush=True)
pipe = DifixPipeline.from_pretrained("nvidia/difix_ref", trust_remote_code=True).to("cuda")
pipe.set_progress_bar_config(disable=True)
import glob
DATA = {"photos": {}, "items": []}
for p in sorted(glob.glob("/content/difix_data/*.json")):
    part = json.load(open(p)); DATA["photos"].update(part["photos"]); DATA["items"] += part["items"]
print(len(DATA["items"]), "renders,", len(DATA["photos"]), "photos", flush=True)
img = lambda b: Image.open(io.BytesIO(base64.b64decode(b))).convert("RGB")
os.makedirs("outputs", exist_ok=True)
for item in DATA["items"]:
    if os.path.exists(f"outputs/{item['id']}_difix.png"):  # rerun on the same runtime after a dropped connection
        continue
    t = time.time()
    render = img(item["render"])
    out = pipe("remove degradation", image=render, ref_image=img(DATA["photos"][item["photo"]]),
               num_inference_steps=1, timesteps=[199], guidance_scale=0.0).images[0]
    out = out.resize(render.size, Image.LANCZOS)
    out.save(f"outputs/{item['id']}_difix.png")
    buf = io.BytesIO(); out.save(buf, "JPEG", quality=88)
    print(f"==IMG {item['id']}_difix.jpg==", flush=True)
    b = base64.b64encode(buf.getvalue()).decode()
    for i in range(0, len(b), 4000):
        print(b[i:i + 4000], flush=True)
    print("==END==", flush=True)
    print(f"{item['id']}: {time.time() - t:.2f} s", flush=True)
print(f"DIFIX DONE in {(time.time() - t0) / 60:.1f} min", flush=True)
'''


def jpeg_b64(path: Path, size: int = 512) -> str:
    im = cv2.resize(cv2.imread(str(path)), (size, size), interpolation=cv2.INTER_AREA)
    return base64.b64encode(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()).decode()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    a = ap.parse_args()
    d = Path(a.dir)
    views = json.loads((d / "views.json").read_text())
    photos = {p.stem: jpeg_b64(p) for p in sorted(d.glob("v*_photo.jpg"))}
    items = [{"id": v["id"], "photo": v["id"].split("_")[0] + "_photo", "render": jpeg_b64(d / f"{v['id']}_render.png")}
             for v in views]
    corridor = d.parent.name
    cdir = Path(__file__).resolve().parents[1] / "work" / "colab"
    cdir.mkdir(parents=True, exist_ok=True)
    # Hive colab_run takes scripts up to 500 kB: ship the images in shards to one kept-alive runtime, then run
    shards, cur, size = [], {"photos": {}, "items": []}, 0
    for kind, key, val in [("photos", k, v) for k, v in photos.items()] + [("items", None, it) for it in items]:
        n = len(val) if kind == "photos" else len(val["render"])
        if size + n > 330_000 and size:
            shards.append(cur); cur, size = {"photos": {}, "items": []}, 0
        if kind == "photos": cur["photos"][key] = val
        else: cur["items"].append(val)
        size += n
    shards.append(cur)
    for i, sh in enumerate(shards):
        p = cdir / f"difix_{corridor}_data{i}.py"
        p.write_text(f"import json, os\nos.makedirs(\"/content/difix_data\", exist_ok=True)\n"
                     f"json.dump({json.dumps(sh)}, open(\"/content/difix_data/{i:02d}.json\", \"w\"))\n"
                     f"print(\"shard {i}\", flush=True)\n", encoding="utf-8")
        print(p, f"{p.stat().st_size / 1e3:.0f} kB")
    run = cdir / f"difix_{corridor}_run.py"
    run.write_text(JOB, encoding="utf-8")
    print(run)


if __name__ == "__main__":
    main()
