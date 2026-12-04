"""Run NVIDIA Difix (nvidia/difix_ref) locally on render/reference pairs.

Needs its own env (old pinned diffusers/transformers), e.g. C:/Users/arnar/tools/difix_env, and a clone of
https://github.com/nv-tlabs/Difix3D (its src/ holds pipeline_difix.py):

    difix_env/Scripts/python.exe scripts/difix_local.py --difix-src <Difix3D>/src --jobs jobs.json [--size 768]

jobs.json: [{"render": path, "ref": path, "out": path}, ...]; finished outputs are skipped (resumable).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--difix-src", required=True)
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--fp32", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, a.difix_src)
    import torch
    from PIL import Image
    from pipeline_difix import DifixPipeline

    # fp16: in fp32 the reference-view attention at 768 px overflows an 8 GB card into shared memory (stalls)
    dtype = torch.float32 if a.fp32 else torch.float16
    pipe = DifixPipeline.from_pretrained("nvidia/difix_ref", trust_remote_code=True, torch_dtype=dtype).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    jobs = [j for j in json.loads(Path(a.jobs).read_text()) if not Path(j["out"]).exists()]
    print(f"{len(jobs)} job(s) to run", flush=True)
    load = lambda p: Image.open(p).convert("RGB").resize((a.size, a.size), Image.LANCZOS)
    t0 = time.time()
    for i, j in enumerate(jobs, 1):
        with torch.no_grad():
            out = pipe("remove degradation", image=load(j["render"]), ref_image=load(j["ref"]),
                       num_inference_steps=1, timesteps=[199], guidance_scale=0.0).images[0]
        Path(j["out"]).parent.mkdir(parents=True, exist_ok=True)
        out.resize((a.size, a.size), Image.LANCZOS).save(j["out"], quality=95)
        if i % 10 == 0 or i == len(jobs):
            print(f"{i}/{len(jobs)} {(time.time() - t0) / i:.2f} s/img, "
                  f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
