"""
In-process 3DGS trainer on gsplat with MCMC densification (hard Gaussian cap),
per-image masks, and a per-image affine colour transform that absorbs
auto-exposure changes (dropped at export).

Input: a COLMAP dataset dir with images/, masks/ (optional) and sparse/0 in TXT
format, already in ENU meters. Output: a standard 3DGS PLY in the same frame.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..colmap_io import read_model_txt
from ..common import log
from ..splats import SH_C0, Splats, sh_rest_count, write_ply

STAGE = "train_3dgs"


@dataclass
class View:
    name: str
    K: np.ndarray            # 3x3 pinhole after undistortion
    viewmat: np.ndarray      # 4x4 world->camera
    width: int
    height: int
    undistort: tuple | None  # (map1, map2) or None


def _parse_cameras(text: str) -> dict[int, tuple[str, int, int, list[float]]]:
    cams = {}
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        p = line.split()
        cams[int(p[0])] = (p[1], int(p[2]), int(p[3]), [float(v) for v in p[4:]])
    return cams


def _intrinsics(model: str, w: int, h: int, prm: list[float]):
    if model == "SIMPLE_PINHOLE":
        f, cx, cy = prm
        return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]]), None
    if model == "PINHOLE":
        fx, fy, cx, cy = prm
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]]), None
    if model in ("SIMPLE_RADIAL", "RADIAL", "OPENCV"):
        if model == "OPENCV":
            fx, fy, cx, cy, k1, k2, p1, p2 = prm
        else:
            fx, cx, cy, k1 = prm[:4]
            fy, k2, p1, p2 = fx, (prm[4] if model == "RADIAL" else 0.0), 0.0, 0.0
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        maps = cv2.initUndistortRectifyMap(K, np.array([k1, k2, p1, p2]), None, K, (w, h), cv2.CV_32FC1)
        return K, maps
    raise ValueError(f"unsupported camera model {model}")


def load_views(data: Path) -> tuple[list[View], np.ndarray, np.ndarray]:
    model = read_model_txt(data / "sparse" / "0")
    cams = _parse_cameras(model.cameras_txt)
    views = []
    for im in sorted(model.images.values(), key=lambda x: x.name):
        m, w, h, prm = cams[im.camera_id]
        K, maps = _intrinsics(m, w, h, prm)
        vm = np.eye(4)
        vm[:3, :3], vm[:3, 3] = im.R, im.tvec
        views.append(View(im.name, K, vm, w, h, maps))
    rgb = np.array([[int(v) for v in r.split()[:3]] for r in model.points_rest], np.float32).reshape(-1, 3)
    return views, model.points_xyz.astype(np.float32), rgb / 255.0


def _ssim_map(a, b, torch, F):
    """Gaussian-window SSIM map for [1,3,H,W] tensors in [0,1]."""
    g = torch.exp(-((torch.arange(11, device=a.device) - 5.0) ** 2) / (2 * 1.5 ** 2))
    g = (g / g.sum())
    win = (g[:, None] @ g[None, :]).expand(3, 1, 11, 11).contiguous()
    conv = lambda x: F.conv2d(x, win, padding=5, groups=3)
    mu_a, mu_b = conv(a), conv(b)
    saa = conv(a * a) - mu_a ** 2
    sbb = conv(b * b) - mu_b ** 2
    sab = conv(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    return ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2))


def train(data: Path, out_ply: Path, tcfg: dict, holdout_every: int = 10, seed: int = 0) -> dict:
    import torch
    import torch.nn.functional as F
    from gsplat import rasterization
    from gsplat.strategy import MCMCStrategy
    from scipy.spatial import cKDTree

    if not torch.cuda.is_available():
        raise RuntimeError("gsplat training needs a CUDA GPU")
    dev = "cuda"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    views, xyz, rgb = load_views(data)
    if len(xyz) < 100:
        raise RuntimeError(f"only {len(xyz)} sparse points to initialise from")
    val_idx = set(range(0, len(views), holdout_every)) if holdout_every and len(views) >= 2 * holdout_every else set()
    train_idx = [i for i in range(len(views)) if i not in val_idx]

    centers = np.array([-(v.viewmat[:3, :3].T @ v.viewmat[:3, 3]) for v in views])
    scene_scale = float(np.linalg.norm(centers - centers.mean(0), axis=1).max() * 1.1) or 1.0

    iters = int(tcfg["iterations"])
    deg = int(tcfg.get("sh_degree", 3))
    cap = int(tcfg["max_gaussians_per_chunk"])
    k_rest = sh_rest_count(deg)

    dist, _ = cKDTree(xyz).query(xyz, k=4)
    init_scale = np.log(np.clip(dist[:, 1:].mean(1), 1e-4, None))  # mean 3-NN distance
    n0 = len(xyz)
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.tensor(xyz, device=dev)),
        "scales": torch.nn.Parameter(torch.tensor(np.repeat(init_scale[:, None], 3, 1), dtype=torch.float32, device=dev)),
        "quats": torch.nn.Parameter(torch.tensor(np.tile([1.0, 0, 0, 0], (n0, 1)), dtype=torch.float32, device=dev)),
        "opacities": torch.nn.Parameter(torch.full((n0,), math.log(0.5 / 0.5), device=dev)),
        "sh0": torch.nn.Parameter(torch.tensor((rgb - 0.5) / SH_C0, device=dev)[:, None, :]),
        "shN": torch.nn.Parameter(torch.zeros((n0, k_rest, 3), device=dev)),
    })
    lrs = {"means": 1.6e-4 * scene_scale, "scales": 5e-3, "quats": 1e-3, "opacities": 5e-2,
           "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    optimizers = {k: torch.optim.Adam([{"params": params[k], "lr": lr, "name": k}], eps=1e-15)
                  for k, lr in lrs.items()}
    means_decay = 0.01 ** (1.0 / iters)

    n_img = len(views)
    use_app = bool(tcfg.get("appearance_embedding", True))
    app_A = torch.nn.Parameter(torch.eye(3, device=dev).repeat(n_img, 1, 1))
    app_b = torch.nn.Parameter(torch.zeros((n_img, 3), device=dev))
    app_opt = torch.optim.Adam([app_A, app_b], lr=1e-3)

    strategy = MCMCStrategy(cap_max=cap, refine_start_iter=500, refine_stop_iter=int(iters * 0.8),
                            refine_every=100)
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state()

    def load(i: int):
        v = views[i]
        img = cv2.imread(str(data / "images" / v.name), cv2.IMREAD_COLOR)
        mpath = data / "masks" / f"{Path(v.name).stem}.png"
        if not mpath.exists():
            mpath = data / "masks" / f"{v.name}.png"
        mask = cv2.imread(str(mpath), cv2.IMREAD_GRAYSCALE) if mpath.exists() else np.full(img.shape[:2], 255, np.uint8)
        if v.undistort is not None:
            img = cv2.remap(img, *v.undistort, cv2.INTER_LINEAR)
            mask = cv2.remap(mask, *v.undistort, cv2.INTER_NEAREST)
        img_t = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).to(dev).float() / 255.0
        return img_t, torch.from_numpy(mask > 127).to(dev)

    def render(i: int, sh_deg: int):
        v = views[i]
        colors = torch.cat([params["sh0"], params["shN"]], 1)
        out, _alpha, info = rasterization(
            params["means"], params["quats"], torch.exp(params["scales"]), torch.sigmoid(params["opacities"]),
            colors, torch.tensor(v.viewmat, dtype=torch.float32, device=dev)[None],
            torch.tensor(v.K, dtype=torch.float32, device=dev)[None], v.width, v.height,
            sh_degree=sh_deg, packed=False)
        return out[0], info

    log(STAGE, f"gsplat: {len(train_idx)} train / {len(val_idx)} val views, {n0} init points, "
               f"cap {cap}, {iters} iters, scene scale {scene_scale:.1f} m")
    order: list[int] = []
    for step in range(iters):
        if not order:
            order = random.sample(train_idx, len(train_idx))
        i = order.pop()
        gt, mask = load(i)
        sh_deg = min(step // 1000, deg)
        pred, info = render(i, sh_deg)
        if use_app:
            pred = pred @ app_A[i].T + app_b[i]
        m = mask[..., None].float()
        denom = m.sum().clamp(min=1.0) * 3
        l1 = (torch.abs(pred - gt) * m).sum() / denom
        ssim = _ssim_map(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None], torch, F)
        ssim_m = (ssim * m.permute(2, 0, 1)[None]).sum() / denom
        loss = 0.8 * l1 + 0.2 * (1.0 - ssim_m)
        loss = loss + 0.01 * torch.sigmoid(params["opacities"]).mean() + 0.01 * torch.exp(params["scales"]).mean()
        if hasattr(strategy, "step_pre_backward"):
            strategy.step_pre_backward(params, optimizers, state, step, info)
        loss.backward()
        for opt in optimizers.values():
            opt.step()
            opt.zero_grad(set_to_none=True)
        if use_app:
            app_opt.step()
            app_opt.zero_grad(set_to_none=True)
        lr_means = optimizers["means"].param_groups[0]["lr"]
        strategy.step_post_backward(params, optimizers, state, step, info, lr=lr_means)
        for g in optimizers["means"].param_groups:
            g["lr"] *= means_decay
        if step % 500 == 0 or step == iters - 1:
            log(STAGE, f"step {step}/{iters} loss {loss.item():.4f} gaussians {len(params['means'])}")

    psnrs = []
    with torch.no_grad():
        A_mean, b_mean = app_A[train_idx].mean(0), app_b[train_idx].mean(0)
        for i in sorted(val_idx):
            gt, mask = load(i)
            pred, _ = render(i, deg)
            if use_app:
                pred = pred @ A_mean.T + b_mean
            mse = (((pred.clamp(0, 1) - gt) ** 2).mean(-1))[mask].mean().item()
            psnrs.append(10 * math.log10(1.0 / max(mse, 1e-10)))

    to_np = lambda t: t.detach().cpu().numpy().astype(np.float32)
    splats = Splats(to_np(params["means"]), to_np(params["scales"]), to_np(params["quats"]),
                    to_np(params["opacities"]), to_np(params["sh0"][:, 0]), to_np(params["shN"]))
    write_ply(splats, out_ply)
    return {"splat_count": len(splats), "val_psnr_db": float(np.mean(psnrs)) if psnrs else None,
            "val_views": len(val_idx)}
