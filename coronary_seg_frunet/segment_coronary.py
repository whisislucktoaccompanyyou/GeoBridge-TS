"""
Standalone 2D Coronary Angiography Vessel Segmentation using FR-UNet (DCA1 pretrained weights).

Pipeline:
1. Multi-scale official FR-UNet preprocessing (bicubic resize -> per-image [0, 1] min-max -> zero-pad mult of 16)
2. 8-fold D4 dihedral Test-Time Augmentation (4 rotations x 2 flips) across scales (default: 300, 384, 512)
3. Official Dual-Threshold Iteration (DTI: 8-connected hysteresis thresholding)
4. Circular FOV masking (excludes black corners / collimator vignette)
5. Main connected coronary tree extraction (removes disconnected electrode dots, rib lines, bottom wires)
6. Pure skeleton-topology top-entry angiography catheter pruning (no external models required)

Usage examples:
    # Download DCA1 pretrained weights (~88.9 MB) automatically:
    python segment_coronary.py --download_weights

    # Segment a single angiogram image:
    python segment_coronary.py --input /path/to/1.png --output /path/to/out_dir

    # Batch segment an entire folder on GPU with visual overlays:
    python segment_coronary.py --input /path/to/images_dir --output /path/to/out_dir --device cuda --save_overlay
"""

import argparse
import hashlib
import os
import sys
import time
import types
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
import torch

# Ensure sibling module import works regardless of current working directory
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from fr_unet_model import FR_UNet

WEIGHTS_URL = (
    "https://github.com/lseventeen/FR-UNet/raw/master/"
    "pretrained_weights/DCA1/checkpoint-epoch40.pth"
)
WEIGHTS_SHA256 = "D908DFFEEC457568488C61DE6DFFE5801A6F00A02C7533048264978EC6312734"
DEFAULT_WEIGHTS_PATH = SCRIPT_DIR / "weights" / "checkpoint-epoch40.pth"
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".pgm"}


def _install_bunch_shim() -> None:
    """Official FR-UNet checkpoints pickle a `bunch.Bunch` config dict; shim it with plain dict."""
    if "bunch" not in sys.modules:
        mod = types.ModuleType("bunch")

        class Bunch(dict):
            pass

        mod.Bunch = Bunch
        sys.modules["bunch"] = mod


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def download_dca1_weights(dst: Path = DEFAULT_WEIGHTS_PATH, verify_sha256: bool = True) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if not verify_sha256 or sha256_file(dst) == WEIGHTS_SHA256:
            print(f"[OK] Weights already present and verified: {dst}")
            return dst
        print(f"[WARN] Existing file checksum mismatch, re-downloading: {dst}")

    print(f"[INFO] Downloading FR-UNet (DCA1) weights (~88.9 MB) from:\n  {WEIGHTS_URL}")
    req = urllib.request.Request(WEIGHTS_URL, headers={"User-Agent": "Mozilla/5.0"})
    tmp = dst.with_suffix(".pth.part")
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        total = int(resp.headers.get("Content-Length", "0") or 0)
        done = 0
        while True:
            buf = resp.read(1 << 18)
            if not buf:
                break
            out.write(buf)
            done += len(buf)
            if total > 0:
                pct = done * 100.0 / total
                print(f"\r  Progress: {done/1e6:.1f}/{total/1e6:.1f} MB ({pct:.1f}%)", end="", flush=True)
    print()
    tmp.replace(dst)

    if verify_sha256:
        actual = sha256_file(dst)
        if actual != WEIGHTS_SHA256:
            raise RuntimeError(f"SHA256 mismatch! Expected {WEIGHTS_SHA256}, got {actual}")
        print(f"[OK] SHA256 verified: {actual}")
    return dst


def load_frunet(weights_path: Path, device: torch.device) -> FR_UNet:
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Weights not found at {weights_path}.\n"
            f"Run with `--download_weights` or download manually from:\n  {WEIGHTS_URL}"
        )
    _install_bunch_shim()
    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    state = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    clean_state = {k.replace("module.", ""): v for k, v in state.items()}

    model = FR_UNet(num_classes=1, num_channels=1, feature_scale=2, dropout=0.2, fuse=True, out_ave=True)
    model.load_state_dict(clean_state, strict=True)
    model.to(device)
    model.eval()
    return model


def infer_single_scale(
    model: FR_UNet,
    img_gray_u8: np.ndarray,
    target_size: int,
    out_size: Tuple[int, int],
    device: torch.device,
    use_d4_tta: bool = True,
) -> np.ndarray:
    """Official FR-UNet preprocessing + optional 8-fold D4 TTA at one scale."""
    im = cv2.resize(img_gray_u8, (target_size, target_size), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    im = (im - im.min()) / (im.max() - im.min() + 1e-6)

    pad_h = (16 - target_size % 16) % 16
    pad_w = (16 - target_size % 16) % 16
    im_pad = np.pad(im, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)

    def _run_batch(arrays: List[np.ndarray]) -> List[np.ndarray]:
        batch = np.stack(arrays, axis=0)[:, None, :, :].astype(np.float32)
        with torch.no_grad():
            x = torch.from_numpy(batch).to(device)
            probs = torch.sigmoid(model(x))[:, 0].cpu().numpy()
        return [probs[i] for i in range(len(arrays))]

    if not use_d4_tta:
        prob_pad = _run_batch([im_pad])[0]
    else:
        augs = []
        for k in range(4):
            r = np.rot90(im_pad, k).copy()
            augs.append(r)
            augs.append(np.fliplr(r).copy())
        # Batch all 8 views on GPU; run sequentially on CPU to keep RAM low
        if device.type == "cuda":
            preds = _run_batch(augs)
        else:
            preds = [_run_batch([a])[0] for a in augs]
        acc = np.zeros_like(im_pad, dtype=np.float32)
        for k in range(4):
            acc += np.rot90(preds[2 * k], -k)
            acc += np.rot90(np.fliplr(preds[2 * k + 1]), -k)
        prob_pad = acc / 8.0

    prob = prob_pad[:target_size, :target_size]
    out_h, out_w = out_size
    prob_out = cv2.resize(prob, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
    return np.clip(prob_out, 0.0, 1.0)


def get_fov_mask(img_gray_u8: np.ndarray, thresh: int = 10, erode_px: int = 12, frame_margin: int = 8) -> np.ndarray:
    """Detect bright angiogram FOV interior and exclude black circular corners & edge vignette."""
    h, w = img_gray_u8.shape
    m = (img_gray_u8 > thresh).astype(np.uint8)
    num, lbl, stats, _ = cv2.connectedComponentsWithStats(m)
    if num > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lbl == largest).astype(np.uint8)
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k_close)
    if erode_px > 0:
        k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        m = cv2.erode(m, k_er)
    if frame_margin > 0 and h > 2 * frame_margin and w > 2 * frame_margin:
        m[:frame_margin, :] = 0
        m[-frame_margin:, :] = 0
        m[:, :frame_margin] = 0
        m[:, -frame_margin:] = 0
    return m.astype(bool)


def official_dti(prob: np.ndarray, h_thresh: float = 0.45, l_thresh: float = 0.30) -> np.ndarray:
    """FR-UNet Dual-Threshold Iteration (8-connected hysteresis thresholding)."""
    high = prob >= h_thresh
    low = prob >= l_thresh
    struct8 = np.ones((3, 3), dtype=int)
    lbl, _ = ndi.label(low, structure=struct8)
    valid = set(np.unique(lbl[high])) - {0}
    return np.isin(lbl, list(valid))


def _skeleton_degree(skel: np.ndarray) -> np.ndarray:
    k = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    deg = cv2.filter2D(skel.astype(np.uint8), -1, k, borderType=cv2.BORDER_CONSTANT)
    return deg * skel.astype(np.uint8)


def _prune_short_spurs(skel: np.ndarray, max_spur_len: int = 24) -> np.ndarray:
    s = skel.copy()
    struct8 = np.ones((3, 3), dtype=int)
    for _ in range(3):
        deg = _skeleton_degree(s)
        branch_pts = deg >= 3
        bp_dil = ndi.binary_dilation(branch_pts, structure=struct8)
        segs = s & (~bp_dil)
        lbl, n = ndi.label(segs, structure=struct8)
        if n == 0:
            break
        removed_any = False
        for cid in range(1, n + 1):
            comp = lbl == cid
            if int(comp.sum()) < max_spur_len and (deg[comp] == 1).any():
                s[comp] = False
                removed_any = True
        if not removed_any:
            break
    return s


def keep_main_tree(mask: np.ndarray, fov_mask: np.ndarray, max_gap_px: float = 10.0) -> np.ndarray:
    """Keep largest connected coronary tree + micro-gap (<= max_gap_px) interior distal segments."""
    struct8 = np.ones((3, 3), dtype=int)
    lbl, n = ndi.label(mask, structure=struct8)
    if n == 0:
        return mask
    sizes = np.bincount(lbl.ravel())
    sizes[0] = 0
    largest_id = int(np.argmax(sizes))
    main_tree = lbl == largest_id
    out = main_tree.copy()

    k_br = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (33, 33))
    fov_core = cv2.erode(fov_mask.astype(np.uint8), k_br).astype(bool)
    dist_to_main = ndi.distance_transform_edt(~main_tree)
    for cid in range(1, n + 1):
        if cid == largest_id:
            continue
        comp = lbl == cid
        if (
            int(sizes[cid]) >= 100
            and float(dist_to_main[comp].min()) <= max_gap_px
            and (comp & (~fov_core)).sum() == 0
        ):
            out |= comp
    return out


def prune_top_catheter(mask: np.ndarray, fov_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pure skeleton-topology catheter pruning:
    Removes long (>=45 px at 512 scale) unbranched chains entering from the top FOV rim
    up to the first anatomical bifurcation (coronary ostium).
    """
    if not mask.any():
        return mask, np.zeros_like(mask)

    h, w = mask.shape
    scale = h / 512.0
    spur_len = max(8, int(round(24 * scale)))
    min_cath_len = max(16, int(round(45 * scale)))
    band_depth = max(14, int(round(42 * scale)))
    y_fov_lim = int(round(110 * scale))
    y_band_cap = int(round(125 * scale))
    x_margin_l = int(round(30 * scale))
    x_margin_r = w - int(round(32 * scale))
    collar_iter = max(2, int(round(4 * scale)))

    skel_raw = skeletonize(mask)
    skel = _prune_short_spurs(skel_raw, max_spur_len=spur_len)

    top_band = np.zeros_like(fov_mask)
    for x in range(max(0, x_margin_l), min(w, x_margin_r)):
        ys = np.where(fov_mask[:, x])[0]
        if len(ys) > 0 and ys[0] < y_fov_lim:
            top_band[ys[0] : min(ys[0] + band_depth, y_band_cap), x] = True

    struct8 = np.ones((3, 3), dtype=int)
    deg = _skeleton_degree(skel)
    branch_pts = deg >= 3
    bp_dil = ndi.binary_dilation(branch_pts, structure=struct8)
    segs = skel & (~bp_dil)
    lbl, n = ndi.label(segs, structure=struct8)

    cath_skel = np.zeros_like(skel)
    for cid in range(1, n + 1):
        comp = lbl == cid
        endpoints = comp & (deg == 1)
        if (endpoints & top_band).any() and int(comp.sum()) >= min_cath_len:
            cath_skel |= comp

    if not cath_skel.any():
        return mask, np.zeros_like(mask)

    bp_collar = ndi.binary_dilation(branch_pts, iterations=collar_iter)
    cath_skel_trimmed = cath_skel & (~bp_collar)
    keep_skel = skel_raw & (~cath_skel_trimmed)
    if not keep_skel.any():
        return mask, np.zeros_like(mask)

    dist_keep = ndi.distance_transform_edt(~keep_skel)
    dist_cath = ndi.distance_transform_edt(~cath_skel_trimmed)
    cath_pixels = mask & (dist_cath < dist_keep)

    cleaned = keep_main_tree(mask & (~cath_pixels), fov_mask, max_gap_px=10.0 * scale)
    return cleaned, cath_pixels


def make_overlay(img_gray_u8: np.ndarray, mask: np.ndarray, pruned: Optional[np.ndarray] = None) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    vis = clahe.apply(img_gray_u8)
    rgb = np.stack([vis, vis, vis], axis=-1).astype(np.float32)
    rgb[mask, 0] = np.clip(rgb[mask, 0] * 0.35 + 255.0 * 0.65, 0, 255)
    rgb[mask, 1] *= 0.35
    rgb[mask, 2] *= 0.35
    if pruned is not None:
        rem = pruned & (~mask)
        rgb[rem, 0] *= 0.3
        rgb[rem, 1] *= 0.5
        rgb[rem, 2] = np.clip(rgb[rem, 2] * 0.3 + 255.0 * 0.7, 0, 255)
    return rgb.astype(np.uint8)


def segment_image(
    model: FR_UNet,
    img_path: Path,
    device: torch.device,
    out_size: Optional[int] = 512,
    scales: Tuple[int, ...] = (300, 384, 512),
    scale_weights: Tuple[float, ...] = (0.20, 0.40, 0.40),
    use_d4_tta: bool = True,
    h_thresh: float = 0.45,
    l_thresh: float = 0.30,
    use_fov_mask: bool = True,
    keep_single_tree: bool = True,
    do_prune_catheter: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Segment one 2D coronary angiogram image.
    Returns: (binary_mask_u8_0_255, prob_map_f32, img_out_gray_u8, dti_raw_bool)
    """
    im_raw = np.array(Image.open(img_path).convert("L"))
    if out_size is None or out_size <= 0:
        oh, ow = im_raw.shape
    else:
        oh, ow = out_size, out_size

    im_out_gray = cv2.resize(im_raw, (ow, oh), interpolation=cv2.INTER_CUBIC)
    fov = get_fov_mask(im_out_gray) if use_fov_mask else np.ones((oh, ow), dtype=bool)

    w_arr = np.array(scale_weights, dtype=np.float32)
    w_arr /= w_arr.sum()
    prob = np.zeros((oh, ow), dtype=np.float32)
    for s, w in zip(scales, w_arr):
        prob += w * infer_single_scale(model, im_raw, s, (oh, ow), device, use_d4_tta=use_d4_tta)
    prob *= fov

    m_dti = official_dti(prob, h_thresh=h_thresh, l_thresh=l_thresh)
    m_cur = keep_main_tree(m_dti, fov, max_gap_px=10.0 * (oh / 512.0)) if keep_single_tree else m_dti
    if do_prune_catheter:
        m_final, _ = prune_top_catheter(m_cur, fov)
    else:
        m_final = m_cur

    mask_u8 = (m_final.astype(np.uint8) * 255)
    return mask_u8, prob, im_out_gray, m_dti


def main():
    parser = argparse.ArgumentParser(description="FR-UNet (DCA1) 2D Coronary Artery Segmentation")
    parser.add_argument("--input", type=str, default=None, help="Input image path or directory of images")
    parser.add_argument("--output", type=str, default=None, help="Output directory for binary PNG masks")
    parser.add_argument("--weights", type=str, default=str(DEFAULT_WEIGHTS_PATH), help="Path to checkpoint-epoch40.pth")
    parser.add_argument("--download_weights", action="store_true", help="Download DCA1 weights automatically")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--out_size", type=int, default=512, help="Output square size (0 = keep original resolution)")
    parser.add_argument("--scales", type=int, nargs="+", default=[300, 384, 512], help="Multi-scale inference sizes")
    parser.add_argument("--scale_weights", type=float, nargs="+", default=[0.20, 0.40, 0.40], help="Weights per scale")
    parser.add_argument("--no_tta", action="store_true", help="Disable 8-fold D4 TTA (8x faster, slightly lower Dice)")
    parser.add_argument("--h_thresh", type=float, default=0.45, help="DTI high threshold")
    parser.add_argument("--l_thresh", type=float, default=0.30, help="DTI low threshold")
    parser.add_argument("--no_fov_mask", action="store_true", help="Disable circular FOV black-corner masking")
    parser.add_argument("--no_single_tree", action="store_true", help="Disable main connected-tree filtering")
    parser.add_argument("--no_prune_catheter", action="store_true", help="Disable top-entry catheter pruning")
    parser.add_argument("--prefix", type=str, default="pred_", help="Filename prefix for saved masks (e.g. pred_)")
    parser.add_argument("--save_overlay", action="store_true", help="Also save visual overlays under output/overlays/")
    parser.add_argument("--save_prob", action="store_true", help="Also save raw probability PNGs under output/probs/")
    args = parser.parse_args()

    weights_path = Path(args.weights)
    if args.download_weights:
        download_dca1_weights(weights_path)
        if args.input is None:
            return

    if args.input is None or args.output is None:
        parser.error("--input and --output are required unless only running --download_weights.")

    if len(args.scales) != len(args.scale_weights):
        args.scale_weights = [1.0 / len(args.scales)] * len(args.scales)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"[INFO] Device: {device} | Scales: {args.scales} | D4-TTA: {not args.no_tta}")

    model = load_frunet(weights_path, device)
    in_path = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if in_path.is_file():
        files = [in_path]
    elif in_path.is_dir():
        files = sorted(p for p in in_path.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    else:
        raise FileNotFoundError(f"Input path does not exist: {in_path}")

    if not files:
        print(f"[WARN] No supported image files found in {in_path}")
        return

    t0 = time.time()
    for i, fpath in enumerate(files, 1):
        t_img = time.time()
        mask_u8, prob, im_gray, m_dti = segment_image(
            model=model,
            img_path=fpath,
            device=device,
            out_size=args.out_size if args.out_size > 0 else None,
            scales=tuple(args.scales),
            scale_weights=tuple(args.scale_weights),
            use_d4_tta=not args.no_tta,
            h_thresh=args.h_thresh,
            l_thresh=args.l_thresh,
            use_fov_mask=not args.no_fov_mask,
            keep_single_tree=not args.no_single_tree,
            do_prune_catheter=not args.no_prune_catheter,
        )
        out_name = f"{args.prefix}{fpath.stem}.png"
        out_file = out_dir / out_name
        Image.fromarray(mask_u8, mode="L").save(out_file)

        if args.save_overlay:
            ov_dir = out_dir / "overlays"
            ov_dir.mkdir(exist_ok=True)
            ov = make_overlay(im_gray, mask_u8 > 127, pruned=m_dti)
            Image.fromarray(ov).save(ov_dir / f"overlay_{fpath.stem}.png")

        if args.save_prob:
            pr_dir = out_dir / "probs"
            pr_dir.mkdir(exist_ok=True)
            Image.fromarray((np.clip(prob, 0, 1) * 255).astype(np.uint8), mode="L").save(
                pr_dir / f"prob_{fpath.stem}.png"
            )

        fg_pct = (mask_u8 > 127).mean() * 100.0
        print(f"[{i}/{len(files)}] {fpath.name} -> {out_name} | size={mask_u8.shape} | fg={fg_pct:.2f}% | {time.time()-t_img:.2f}s")

    print(f"[DONE] Processed {len(files)} image(s) in {time.time()-t0:.2f}s -> {out_dir}")


if __name__ == "__main__":
    main()
