"""
Core Zero-Crop Logo Tracer & Removal Engine (100% Offline).
Supports photos (.png, .jpg, .jpeg, .webp, .bmp) and videos (.mp4, .mov, .mkv, .webm, .avi).
Methods:
  - auto: Reverse Alpha-Blend on translucent sparkles; Content-Aware NS+grain on flat studio/opaque marks
  - reverse_alpha: Exact pixel-level un-blending against fitted 2D local plane + optional edge ring polish
  - inpaint_ns / inpaint_telea: OpenCV content-aware inpainting (works on any opaque mark/text/box!)
"""
from __future__ import annotations
import base64
import io
import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid
import zipfile
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

APP_DIR = Path(__file__).resolve().parent
TPL_DIR = APP_DIR / "templates"
def _find_ffmpeg() -> Path:
    env_ff = os.environ.get("FFMPEG_PATH", "").strip()
    if env_ff and Path(env_ff).exists():
        return Path(env_ff)
    local_cands = [
        APP_DIR / "tools" / "ffmpeg" / "ffmpeg.exe",
        APP_DIR / "tools" / "ffmpeg" / "ffmpeg",
        APP_DIR.parent / "tools" / "ffmpeg" / "ffmpeg.exe",
        APP_DIR.parent / "tools" / "ffmpeg" / "ffmpeg",
    ]
    for cand in local_cands:
        if cand.exists():
            return cand
    found = shutil.which("ffmpeg")
    return Path(found) if found else Path("ffmpeg")


FFMPEG_PATH = _find_ffmpeg()

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
VID_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
ZIP_EXTS = {".zip"}
VALID_QUALITIES = {"original", "1080", "720", "480"}


class JobCancelled(RuntimeError):
    """Raised when a user cleanly cancels an active cleanup job."""


def load_templates() -> Dict[str, np.ndarray]:
    photo = np.load(TPL_DIR / "star_photo_62.npy").astype(np.float32)
    video = np.load(TPL_DIR / "star_video_56.npy").astype(np.float32)
    return {"photo": photo, "video": video}


TEMPLATES = load_templates()


def is_video_file(path: Path) -> bool:
    return path.suffix.lower() in VID_EXTS


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMG_EXTS


def is_zip_file(path: Path) -> bool:
    return path.suffix.lower() in ZIP_EXTS


def _is_junk_zip_member(name: str) -> bool:
    parts = Path(name).parts
    if not name or name.endswith("/"):
        return True
    if any(p == "__MACOSX" or p.startswith(".") for p in parts):
        return True
    return False


def _short_side_dims(w: int, h: int, target_p: int) -> Tuple[int, int]:
    """Scale preserving exact aspect ratio so the SHORT side matches target_p (works for 16:9 AND 9:16!)."""
    short = min(w, h)
    if short <= 0 or target_p <= 0:
        return w, h
    if w >= h:
        nh = target_p
        nw = int(round(w * (target_p / h)))
    else:
        nw = target_p
        nh = int(round(h * (target_p / w)))
    nw = max(2, nw + (nw % 2))
    nh = max(2, nh + (nh % 2))
    return nw, nh


def inspect_zip(src_zip: Path) -> Dict:
    """Safely inspect a ZIP archive for supported photos & videos."""
    imgs, vids = [], []
    with zipfile.ZipFile(src_zip, "r") as zf:
        for info in zf.infolist():
            if _is_junk_zip_member(info.filename):
                continue
            ext = Path(info.filename).suffix.lower()
            if ext in IMG_EXTS:
                imgs.append(info.filename)
            elif ext in VID_EXTS:
                vids.append(info.filename)
    return {
        "kind": "zip",
        "width": 0,
        "height": 0,
        "fps": 0,
        "frames": len(imgs) + len(vids),
        "duration": 0.0,
        "zip_stats": {"images": len(imgs), "videos": len(vids), "total": len(imgs) + len(vids), "members": (imgs + vids)[:200]},
    }


def extract_zip_preview_rgb(src_zip: Path) -> Optional[np.ndarray]:
    """Return first image (or video frame 0) thumbnail RGB from a ZIP archive."""
    with zipfile.ZipFile(src_zip, "r") as zf:
        members = [i for i in zf.infolist() if not _is_junk_zip_member(i.filename)]
        for info in members:
            ext = Path(info.filename).suffix.lower()
            if ext in IMG_EXTS:
                try:
                    with zf.open(info) as f:
                        return np.array(Image.open(io.BytesIO(f.read())).convert("RGB"), dtype=np.uint8)
                except Exception:
                    continue
        for info in members:
            ext = Path(info.filename).suffix.lower()
            if ext in VID_EXTS:
                tmp_path = None
                try:
                    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
                        tmp_path = Path(tf.name)
                        with zf.open(info) as f:
                            shutil.copyfileobj(f, tf)
                    return read_frame_rgb(tmp_path, 0)
                except Exception:
                    continue
                finally:
                    if tmp_path and tmp_path.exists():
                        tmp_path.unlink(missing_ok=True)
    return None


def _highpass(gray: np.ndarray, ksize: int = 19) -> np.ndarray:
    k = ksize if ksize % 2 == 1 else ksize + 1
    g = gray.astype(np.float32)
    blur = cv2.GaussianBlur(g, (k, k), 0)
    return g - blur


def _corner_roi(w: int, h: int, corner: str) -> Tuple[int, int, int, int]:
    if corner == "bl":
        return 0, int(h * 0.68), int(w * 0.32), h
    if corner == "tr":
        return int(w * 0.68), 0, w, int(h * 0.32)
    if corner == "tl":
        return 0, 0, int(w * 0.32), int(h * 0.32)
    if corner == "full":
        return 0, 0, w, h
    # default bottom-right
    return int(w * 0.68), int(h * 0.68), w, h


def fit_bg_plane(patch_rgb: np.ndarray, border: int = 4) -> np.ndarray:
    """Robust 2D plane fit ignoring outlier bright pixels (e.g. a second star touching one edge!)."""
    bh, bw = patch_rgb.shape[:2]
    b = max(2, min(border, bh // 5, bw // 5))
    mb = np.zeros((bh, bw), dtype=bool)
    mb[:b, :] = True
    mb[-b:, :] = True
    mb[:, :b] = True
    mb[:, -b:] = True
    ys, xs = np.where(mb)
    pf = patch_rgb.astype(np.float64)
    lum = pf[ys, xs].mean(axis=1)
    # Reject top 25% brightest border pixels if variance suggests a neighboring star overlaps the border
    if lum.std() > 14.0:
        keep = lum <= np.percentile(lum, 75)
        if keep.sum() >= 12:
            ys, xs = ys[keep], xs[keep]
    A = np.column_stack([xs, ys, np.ones_like(xs)])
    yg, xg = np.mgrid[0:bh, 0:bw]
    bg = np.zeros_like(patch_rgb, dtype=np.float64)
    for ch in range(3):
        coef, *_ = np.linalg.lstsq(A, pf[ys, xs, ch], rcond=None)
        bg[:, :, ch] = coef[0] * xg + coef[1] * yg + coef[2]
    return bg


def _peel_alpha_raw(rgb: np.ndarray, x: int, y: int, sz: int, a_tpl: np.ndarray, target_peak: float) -> Tuple[np.ndarray, np.ndarray]:
    """Pure pixel-exact reverse alpha-blend without premature edge inpainting."""
    cur_max = float(a_tpl.max())
    a_s = np.clip(a_tpl * (target_peak / max(cur_max, 1e-4)), 0.0, 0.85)
    a_s[a_s < 0.025] = 0.0
    patch = rgb[y:y + sz, x:x + sz].astype(np.float64)
    a3 = a_s[:, :, None]
    rec = np.clip((patch - a3 * 255.0) / np.maximum(0.25, 1.0 - a3), 0, 255).astype(np.uint8)
    out = rgb.copy()
    out[y:y + sz, x:x + sz] = rec
    sb = (a_s > 0.04).astype(np.uint8) * 255
    k3 = np.ones((3, 3), np.uint8)
    ring = cv2.subtract(cv2.dilate(sb, k3, iterations=1), cv2.erode(sb, k3, iterations=1))
    return out, ring


def _local_star_ncc(rgb: np.ndarray, x: int, y: int, a_tpl: np.ndarray) -> float:
    """Fast single-box correlation check (0.68 high-pass + 0.32 raw) to confirm a star is truly present at (x, y)."""
    h, w = rgb.shape[:2]
    sz = a_tpl.shape[0]
    if x < 0 or y < 0 or x + sz > w or y + sz > h:
        return 0.0
    patch = cv2.cvtColor(rgb[y:y + sz, x:x + sz], cv2.COLOR_RGB2GRAY).astype(np.float32)
    tpl_raw = (a_tpl / max(float(a_tpl.max()), 1e-4) * 255.0).astype(np.float32)
    k = max(7, int(round(sz * 0.33)) | 1)
    p_hp = _highpass(patch, k)
    t_hp = _highpass(tpl_raw, k)
    if p_hp.std() < 1e-3 or t_hp.std() < 1e-3 or patch.std() < 1e-3:
        return 0.0
    r_hp = float(cv2.matchTemplate(p_hp, t_hp, cv2.TM_CCOEFF_NORMED)[0, 0])
    r_raw = float(cv2.matchTemplate(patch, tpl_raw, cv2.TM_CCOEFF_NORMED)[0, 0])
    return 0.68 * r_hp + 0.32 * r_raw


def _robust_star_alpha_est(rgb: np.ndarray, x: int, y: int, a_tpl: np.ndarray) -> float:
    """
    Robust alpha estimator that survives hard dark/bright tile edges crossing ONE side of the star.
    Compares full border vs cleanest left/right/top/bottom half background against the bright star core.
    """
    h, w = rgb.shape[:2]
    sz = a_tpl.shape[0]
    if x < 0 or y < 0 or x + sz > w or y + sz > h:
        return 0.0
    g = cv2.cvtColor(rgb[y:y + sz, x:x + sz], cv2.COLOR_RGB2GRAY).astype(np.float32)
    a_n = a_tpl / max(float(a_tpl.max()), 1e-4)
    core_m = a_n > 0.62
    bg_m = a_n < 0.05
    if core_m.sum() < 10 or bg_m.sum() < 20:
        return 0.0
    # Evaluate full bg and left/right halves; pick lowest-variance clean half if edge crosses the star!
    cands = [g[bg_m]]
    mid = sz // 2
    for half_g, half_m in ((g[:, :mid], bg_m[:, :mid]), (g[:, mid:], bg_m[:, mid:]), (g[:mid, :], bg_m[:mid, :]), (g[mid:, :], bg_m[mid:, :])):
        if half_m.sum() >= 18:
            cands.append(half_g[half_m])
    best_bg_vals = min(cands, key=lambda arr: float(arr.std()))
    bg_med = float(np.median(best_bg_vals))
    core_med = float(np.median(g[core_m]))
    return float((core_med - bg_med) / max(30.0, 255.0 - bg_med))


def detect_veo_wordmark(frames_bgr: List[np.ndarray], corner: str = "br") -> Optional[Tuple[int, int, int, int, np.ndarray]]:
    """
    Detects tiny static translucent corner text watermarks (such as Google Veo's bottom-right 'Veo' glyphs)
    via temporal consistency across sampled video frames.
    Returns (x0, y0, x1, y1, binary_mask_uint8) or None when no static corner text exists (zero false positives!).
    """
    if len(frames_bgr) < 6:
        return None
    h, w = frames_bgr[0].shape[:2]
    pw, ph = min(84, max(56, int(w * 0.065))), min(44, max(28, int(h * 0.060)))
    if corner == "bl":
        x0, y0, x1, y1 = 0, h - ph, pw, h
    elif corner == "tr":
        x0, y0, x1, y1 = w - pw, 0, w, ph
    elif corner == "tl":
        x0, y0, x1, y1 = 0, 0, pw, ph
    else:
        x0, y0, x1, y1 = w - pw, h - ph, w, h

    hps = []
    for fr in frames_bgr:
        c = cv2.cvtColor(fr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        bg = cv2.GaussianBlur(c, (11, 11), 3.0)
        hps.append(c - bg)
    stack = np.stack(hps, axis=0)
    # A real static watermark stays consistently positive in at least 75% of frames (p25 > 4.2)!
    p25 = np.percentile(stack, 25, axis=0)
    med = np.median(stack, axis=0)
    # Ignore the outer 3px frame border where edge compression rings happen
    valid = np.zeros_like(med, dtype=np.uint8)
    valid[3:ph - 3, 3:pw - 3] = 1
    raw_bin = ((p25 > 4.0) & (med > 8.0) & (valid == 1)).astype(np.uint8) * 255
    if int((raw_bin > 0).sum()) < 25:
        return None

    # Keep only compact glyph-sized connected components (reject long floor/road/table edges!)
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(raw_bin, connectivity=8)
    kept = np.zeros_like(raw_bin)
    blob_count = 0
    for lbl in range(1, n_lbl):
        bx, by, bw, bh, area = stats[lbl]
        if 4 <= area <= 260 and 2 <= bw <= 28 and 4 <= bh <= 22:
            kept[labels == lbl] = 255
            blob_count += 1
    if blob_count < 2:
        return None
    ys, xs = np.where(kept > 0)
    tx0, tx1 = int(xs.min()), int(xs.max())
    ty0, ty1 = int(ys.min()), int(ys.max())
    tw, th = tx1 - tx0 + 1, ty1 - ty0 + 1
    tot_area = int((kept > 0).sum())
    # Typical 'Veo' wordmark spans ~22-56px wide x 8-22px tall with sparse glyph fill (~0.10-0.65)
    if not (14 <= tw <= 62 and 7 <= th <= 24 and 32 <= tot_area <= 520):
        return None
    fill = tot_area / float(max(1, tw * th))
    if not (0.09 <= fill <= 0.68):
        return None
    mask = cv2.dilate(kept, np.ones((3, 3), np.uint8), iterations=1)
    return (x0, y0, x1, y1, mask)


def _star_rim_mask(a_tpl: np.ndarray, ksize: int = 3, thresh: float = 0.06) -> np.ndarray:
    sb = (a_tpl > thresh).astype(np.uint8) * 255
    k = np.ones((ksize, ksize), np.uint8)
    return cv2.subtract(cv2.dilate(sb, k, iterations=1), cv2.erode(sb, k, iterations=1))


def _fit_star_alpha_ls(rgb: np.ndarray, x: int, y: int, sz: int, a_tpl: np.ndarray) -> float:
    """Least-squares exact effective alpha assuming I = (1-a)*B + a*255 (normalized shape)."""
    patch = rgb[y:y + sz, x:x + sz].astype(np.float64)
    bg = fit_bg_plane(patch, border=4)
    shape = (a_tpl / max(float(a_tpl.max()), 1e-4))[:, :, None]
    num = float(np.sum((patch - bg) * shape * (255.0 - bg)))
    den = float(np.sum((shape * (255.0 - bg)) ** 2)) + 1e-6
    return num / den


def _refine_highres_star(rgb: np.ndarray, bx: int, by: int, bsz: int, tpl_base: np.ndarray, max_alpha: float = 0.64) -> Tuple[int, int, int, float]:
    """Sub-pixel-style 1px/2px shift, size, and alpha refinement for >1600px Gemini Web / 2K Flow PNGs."""
    h, w = rgb.shape[:2]
    best = (1e9, bx, by, bsz, 0.30)
    sz_cands = sorted({max(28, bsz + d) for d in (-2, 0, 2) if bsz + d < min(w, h)})
    for sz in sz_cands:
        t = tpl_base if sz == tpl_base.shape[0] else resize_alpha_tpl(tpl_base, sz)
        a_n = np.clip((t / max(float(t.max()), 1e-4) - 0.08) / 0.87, 0.0, 1.0)
        edge_m = _star_rim_mask(a_n, ksize=5, thresh=0.18) > 0
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                x, y = bx + dx, by + dy
                if x < 2 or y < 2 or x + sz + 2 >= w or y + sz + 2 >= h:
                    continue
                a_ls = _fit_star_alpha_ls(rgb, x, y, sz, t)
                if a_ls < 0.14 or a_ls > max_alpha + 0.08:
                    continue
                a_try = float(np.clip(a_ls, 0.20, max_alpha))
                a3 = np.clip(a_n * a_try, 0.0, 0.88)[:, :, None]
                p = rgb[y:y + sz, x:x + sz].astype(np.float64)
                rec = np.clip((p - a3 * 255.0) / np.maximum(0.15, 1.0 - a3), 0, 255).astype(np.uint8)
                g = cv2.cvtColor(rec, cv2.COLOR_RGB2GRAY).astype(np.float64)
                gx = np.abs(np.diff(g, axis=1))
                gy = np.abs(np.diff(g, axis=0))
                score = float(gx[edge_m[:, :-1]].mean() + gy[edge_m[:-1, :]].mean())
                if score < best[0]:
                    best = (score, x, y, sz, a_try)
    return best[1], best[2], best[3], round(best[4], 4)


def _directed_boundary_metrics(
    rgb: np.ndarray,
    tpl_base: np.ndarray,
    x: int,
    y: int,
    sz: int,
    a_peak: float,
) -> Dict[str, float]:
    """Measure inward step gradient along the 4-point star perimeter before/after reverse-blend."""
    ih, iw = rgb.shape[:2]
    pad = max(8, int(round(sz * 0.25)))
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(iw, x + sz + pad), min(ih, y + sz + pad)
    patch = rgb[y0:y1, x0:x1].astype(np.float32)
    ph, pw = patch.shape[:2]
    ts = tpl_base if sz == tpl_base.shape[0] else resize_alpha_tpl(tpl_base, sz)
    ts_n = ts / max(float(ts.max()), 1e-4)
    alpha_full = np.zeros((ph, pw), dtype=np.float32)
    ox, oy = x - x0, y - y0
    alpha_full[oy:oy + sz, ox:ox + sz] = np.clip(ts_n * a_peak, 0.0, 0.90)

    gx_a = cv2.Sobel(alpha_full, cv2.CV_32F, 1, 0, ksize=3)
    gy_a = cv2.Sobel(alpha_full, cv2.CV_32F, 0, 1, ksize=3)
    gmag_a = np.hypot(gx_a, gy_a)
    ring = gmag_a > (0.15 * gmag_a.max())
    if not ring.any():
        return {"b_med": 0.0, "b_fp": 0.0, "b_abs": 0.0, "b_qmin": 0.0, "a_med": 0.0, "a_fp": 0.0, "a_abs": 0.0}
    nx = gx_a[ring] / (gmag_a[ring] + 1e-6)
    ny = gy_a[ring] / (gmag_a[ring] + 1e-6)
    ys_r, xs_r = np.where(ring)
    cy, cx = oy + sz / 2.0, ox + sz / 2.0
    q_masks = [((ys_r - cy) * sy >= 0) & ((xs_r - cx) * sx >= 0) for sy in (-1, 1) for sx in (-1, 1)]

    def _dot_stats(im3: np.ndarray) -> Tuple[float, float, float, float]:
        gl = cv2.cvtColor(np.clip(im3, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
        gx = cv2.Sobel(gl, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gl, cv2.CV_32F, 0, 1, ksize=3)
        d = gx[ring] * nx + gy[ring] * ny
        q_fracs = [float(np.mean(d[m] > 2.0)) for m in q_masks if m.sum() >= 5]
        return (
            float(np.median(d)),
            float(np.mean(d > 2.0)),
            float(np.mean(np.abs(d))),
            min(q_fracs) if q_fracs else 0.0,
        )

    b_med, b_fp, b_abs, b_qmin = _dot_stats(patch)
    unb = np.clip((patch - 255.0 * alpha_full[..., None]) / np.maximum(1.0 - alpha_full[..., None], 1e-3), 0.0, 255.0)
    a_med, a_fp, a_abs, _ = _dot_stats(unb)
    return {
        "b_med": b_med, "b_fp": b_fp, "b_abs": b_abs, "b_qmin": b_qmin,
        "a_med": a_med, "a_fp": a_fp, "a_abs": a_abs,
    }


def _verify_boundary_star(
    rgb: np.ndarray,
    det: Dict,
    tpl_base: np.ndarray,
    max_alpha: float = 0.66,
) -> Optional[Tuple[int, int, int, float]]:
    """
    Fallback detector for busy/textured/wireframe photos where raw NCC drops to ~0.25-0.45.
    Confirms a genuine translucent white star only if all 4 quadrants show a positive
    inward step AND reverse-blending collapses the total boundary gradient cleanly.
    """
    if float(det.get("ncc", 0.0)) < 0.25:
        return None
    h, w = rgb.shape[:2]
    bx, by, bsz = int(det["x"]), int(det["y"]), int(det["w"])
    if bsz < 36:
        return None
    best = None
    step_s = max(2, int(round(bsz * 0.04)))
    for sz in range(max(36, bsz - 6), min(min(w, h) - 4, bsz + 9), step_s):
        for dy in (-4, -2, 0, 2, 4):
            for dx in (-4, -2, 0, 2, 4):
                x, y = bx + dx, by + dy
                if x < 1 or y < 1 or x + sz + 1 >= w or y + sz + 1 >= h:
                    continue
                m = _directed_boundary_metrics(rgb, tpl_base, x, y, sz, 0.30)
                score = m["b_med"] * m["b_qmin"]
                if best is None or score > best[0]:
                    best = (score, x, y, sz, m)
    if best is None:
        return None
    _, x, y, sz, m0 = best
    if m0["b_med"] < 18.0 or m0["b_fp"] < 0.72 or m0["b_qmin"] < 0.62:
        return None

    hi = int(round(min(0.68, max_alpha) * 100))
    best_a = None
    for a100 in range(12, hi + 1, 2):
        a = a100 / 100.0
        ma = _directed_boundary_metrics(rgb, tpl_base, x, y, sz, a)
        if best_a is None or abs(ma["a_med"]) < best_a[0]:
            best_a = (abs(ma["a_med"]), a, ma)
    if best_a is None:
        return None
    _, a_fit, _ = best_a
    # Fine 0.01 alpha refinement
    for da in (-0.01, 0.0, 0.01):
        a_try = round(float(np.clip(a_fit + da, 0.12, max_alpha)), 3)
        mt = _directed_boundary_metrics(rgb, tpl_base, x, y, sz, a_try)
        if abs(mt["a_med"]) < best_a[0]:
            best_a = (abs(mt["a_med"]), a_try, mt)
    _, a_fit, ma = best_a
    if (ma["a_abs"] < m0["b_abs"] * 0.88) and (abs(ma["a_med"]) < m0["b_med"] * 0.25):
        return x, y, sz, float(a_fit)
    return None


def _expanded_corner_roi(w: int, h: int, corner: str) -> Tuple[int, int, int, int]:
    if corner == "bl":
        return 0, int(h * 0.62), int(w * 0.50), h
    if corner == "tr":
        return int(w * 0.50), 0, w, int(h * 0.38)
    if corner == "tl":
        return 0, 0, int(w * 0.50), int(h * 0.38)
    if corner == "full":
        return 0, 0, w, h
    return int(w * 0.50), int(h * 0.62), w, h


def recursive_clean_frame(
    rgb: np.ndarray,
    anchor: Optional[Dict] = None,
    is_video: bool = False,
    corner: str = "br",
    ring_px: float = 2.0,
    user_strength: Optional[float] = None,
    max_passes: int = 6,
    ncc_stop: float = 0.42,
    alpha_stop: float = 0.045,
    grain: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict]:
    """
    RECURSIVE SELF-VERIFYING ZERO-CROP LOGO REMOVER:
    Keeps iterating on a single frame — peeling anchor, drifting/stacked 2nd stars,
    bright leftovers (e.g. 2K Gemini Web alpha~0.56!), and subtle edge hairlines —
    until `ncc < ncc_stop` AND `|residual_alpha| <= alpha_stop`, or `max_passes` is reached.
    Never crops, resizes, or alters dimensions.
    """
    h, w = rgb.shape[:2]
    tpl_base = TEMPLATES["video" if is_video else "photo"]
    highres_photo = (not is_video) and (max(w, h) >= 1800)
    max_allowed_alpha = 0.64 if highres_photo else 0.38
    default_peak = float(user_strength) if (user_strength is not None and user_strength > 0) else (0.2927 if is_video else 0.2991)

    cur = rgb.copy()
    rx0, ry0, rx1, ry1 = _expanded_corner_roi(w, h, corner)
    global_ring = np.zeros((h, w), dtype=np.uint8)
    band_pass_enabled = is_video and (corner in ("br", "bl"))
    hits: List[Dict] = []
    if rng is None:
        rng = np.random.default_rng(2026)

    # Studio-grey opaque mark short-circuit (single clean NS+grain pass, verified once)
    if anchor is not None and anchor.get("studio_opaque", False):
        cur = remove_mark_from_frame(cur, anchor, is_video=is_video, method="inpaint_ns", ring_px=ring_px, grain=grain, rng=rng)
        return cur, {
            "passes": 1,
            "converged": True,
            "final_ncc": 0.0,
            "hits": [{"x": anchor["x"], "y": anchor["y"], "w": anchor["w"], "h": anchor["h"], "alpha": 1.0, "ncc": anchor.get("ncc", 1.0), "role": "studio_ns"}],
        }

    # Check if canonical anchor applies on standard 1K Flow photos (1344x756)
    active_anchor = anchor
    if active_anchor is None and (not is_video) and (w, h) == (1344, 756) and corner == "br":
        active_anchor = {"x": 1187, "y": 599, "w": 62, "h": 62, "ncc": 0.90, "est_alpha": 0.2991, "studio_opaque": False}

    # Track per-pass position/size to prevent infinite re-peeling loops on textured wood/brick
    last_ncc = 1.0
    converged = False
    passes_done = 0
    touched_boxes: Dict[Tuple[int, int, int], int] = {}

    for p_idx in range(max_passes):
        passes_done = p_idx + 1
        did_edit = False

        # Pass 1: peel locked anchor first — STRICTLY gated by actual per-frame presence on video!
        if p_idx == 0 and active_anchor is not None and not active_anchor.get("studio_opaque", False):
            ax, ay, asz = int(active_anchor["x"]), int(active_anchor["y"]), int(min(active_anchor.get("w", 56), active_anchor.get("h", 56)))
            ax = max(0, min(w - asz, ax))
            ay = max(0, min(h - asz, ay))
            a_tpl = tpl_base if asz == tpl_base.shape[0] else resize_alpha_tpl(tpl_base, asz)
            a_ls0 = _fit_star_alpha_ls(cur, ax, ay, asz, a_tpl)
            a_rob = _robust_star_alpha_est(cur, ax, ay, a_tpl) if is_video else a_ls0
            loc_ncc = _local_star_ncc(cur, ax, ay, a_tpl) if is_video else 1.0

            if highres_photo and user_strength is None and asz >= 80:
                ax, ay, asz, peel_a = _refine_highres_star(cur, ax, ay, asz, tpl_base, max_alpha=max_allowed_alpha)
                a_tpl = tpl_base if asz == tpl_base.shape[0] else resize_alpha_tpl(tpl_base, asz)
                a_tpl = np.clip((a_tpl / max(float(a_tpl.max()), 1e-4) - 0.08) / 0.87, 0.0, 1.0) * float(a_tpl.max())
            elif user_strength is not None and user_strength > 0:
                peel_a = float(user_strength)
            elif is_video:
                # Fade-aware video peel: prevent over-subtracting fading stars or high-contrast dark tile crossings!
                eff_a = a_rob if a_rob > 0.04 else a_ls0
                peel_a = float(np.clip(eff_a, 0.08, default_peak + 0.02)) if loc_ncc < 0.78 else default_peak
            else:
                peel_a = float(np.clip(a_ls0, 0.24, max_allowed_alpha)) if (highres_photo and a_ls0 > 0.34) else default_peak

            # CRITICAL FADE GUARD: on video, skip static anchor completely once the star vanishes (zero dark ghost!)
            star_present = bool(user_strength) or (
                (loc_ncc >= 0.42 and max(a_ls0, a_rob) >= 0.09) if is_video else (a_ls0 >= 0.10)
            )
            if star_present:
                cur, r1 = _peel_alpha_raw(cur, ax, ay, asz, a_tpl, peel_a)
                rk_sz = 5 if (highres_photo and asz >= 80) else 3
                if rk_sz == 5:
                    r1 = _star_rim_mask(a_tpl, ksize=5, thresh=0.08)
                global_ring[ay:ay + asz, ax:ax + asz] = np.maximum(global_ring[ay:ay + asz, ax:ax + asz], r1)
                hits.append({"pass": passes_done, "x": ax, "y": ay, "w": asz, "h": asz, "alpha": round(peel_a, 4), "ncc": round(float(loc_ncc if is_video else active_anchor.get("ncc", 0.9)), 3), "role": "anchor"})
                touched_boxes[(ax // 6, ay // 6, asz // 6)] = 1
                did_edit = True

        # Re-detect ANY remaining ghost star, bright high-alpha leftover, or drifting 2nd star!
        det = detect_logo(cur, is_video=is_video, corner=corner, search_window=(rx0, ry0, rx1, ry1))
        cur_ncc = float(det["ncc"])
        last_ncc = cur_ncc

        if cur_ncc >= ncc_stop:
            dx, dy, dsz = int(det["x"]), int(det["y"]), int(det["w"])
            t_s = tpl_base if dsz == tpl_base.shape[0] else resize_alpha_tpl(tpl_base, dsz)
            a_ls = _fit_star_alpha_ls(cur, dx, dy, dsz, t_s)
            a_rob_d = _robust_star_alpha_est(cur, dx, dy, t_s) if is_video else a_ls
            # On high-contrast video edges (like Veo tile crossings), prefer robust half-plane alpha over skewed LS!
            a_eff = min(a_ls, a_rob_d) if (is_video and a_rob_d > 0.04) else (a_rob_d if (is_video and a_rob_d > 0.06 and a_ls <= 0.04) else a_ls)
            bkey = (dx // 6, dy // 6, dsz // 6)
            prev_n = touched_boxes.get(bkey, 0)
            # Only treat a DIFFERENT location as a 2nd/drifting star if NCC >= 0.56 (prevents biting glowing buttons/highlights!)
            same_spot = prev_n >= 1 or (active_anchor is not None and abs(dx - active_anchor["x"]) <= 18 and abs(dy - active_anchor["y"]) <= 28)
            if (not same_spot) and cur_ncc < 0.56:
                converged = True
                break

            # Case 1: Bright positive residual star (stacked 2nd star OR drifted star OR >0.30 Web alpha!)
            if a_eff > alpha_stop and prev_n < 3:
                if highres_photo and p_idx == 0 and dsz >= 80 and prev_n == 0 and user_strength is None:
                    dx, dy, dsz, peel_a = _refine_highres_star(cur, dx, dy, dsz, tpl_base, max_alpha=max_allowed_alpha)
                    t_s = tpl_base if dsz == tpl_base.shape[0] else resize_alpha_tpl(tpl_base, dsz)
                    t_s = np.clip((t_s / max(float(t_s.max()), 1e-4) - 0.08) / 0.87, 0.0, 1.0) * float(t_s.max())
                else:
                    # Gentle damped step on re-peels prevents overshooting into a dark diamond!
                    damp = 1.0 if prev_n == 0 else 0.72
                    cap_a = (default_peak + 0.02) if is_video else max_allowed_alpha
                    peel_a = float(np.clip(a_eff * damp, 0.05, cap_a))

                cur, rk = _peel_alpha_raw(cur, dx, dy, dsz, t_s, peel_a)
                rk_sz = 5 if (highres_photo and dsz >= 80) else 3
                rk = cv2.dilate(rk, np.ones((rk_sz, rk_sz), np.uint8), iterations=1) if prev_n >= 1 else _star_rim_mask(t_s, ksize=rk_sz, thresh=0.06)
                global_ring[dy:dy + dsz, dx:dx + dsz] = np.maximum(global_ring[dy:dy + dsz, dx:dx + dsz], rk)
                hits.append({"pass": passes_done, "x": dx, "y": dy, "w": dsz, "h": dsz, "alpha": round(peel_a, 4), "ncc": round(cur_ncc, 3), "role": "drifting_or_residual"})
                touched_boxes[bkey] = prev_n + 1
                did_edit = True

            # Case 2: Only a faint outline/edge hairline remains (a_ls <= alpha_stop, ncc still triggered!)
            elif prev_n >= 1 or (did_edit and global_ring.any()):
                rk = _star_rim_mask(t_s, ksize=5 if prev_n >= 2 else 3, thresh=0.05)
                ys_r, xs_r = np.where(rk > 0)
                if len(ys_r) > 0:
                    sub_bgr = cur[dy:dy + dsz, dx:dx + dsz, ::-1].copy()
                    pol = cv2.inpaint(sub_bgr, rk, min(4.2, max(1.8, float(ring_px) + 0.8 * prev_n)), cv2.INPAINT_TELEA)[:, :, ::-1]
                    cur[dy:dy + dsz, dx:dx + dsz] = pol
                    hits.append({"pass": passes_done, "x": dx, "y": dy, "w": dsz, "h": dsz, "alpha": 0.0, "ncc": round(cur_ncc, 3), "role": "rim_polish"})
                    touched_boxes[bkey] = prev_n + 1
                    did_edit = True

            # Also hunt stray baked-in Flow I2V stars across the FULL bottom horizontal band!
            # (Catches vertical 720x1280 clips where a 2nd star sits at bottom-center x=260..360 even across shirt seams!)
            if is_video and p_idx == 0 and corner in ("br", "bl") and band_pass_enabled:
                for _b_try in range(2):
                    b_det = detect_logo(cur, is_video=True, corner=corner, search_window=(0, int(h * 0.62), w, h))
                    bx, by, bsz = int(b_det["x"]), int(b_det["y"]), int(b_det["w"])
                    if float(b_det["ncc"]) < 0.48 or not (38 <= bsz <= 72):
                        break
                    bkey2 = (bx // 6, by // 6, bsz // 6)
                    if touched_boxes.get(bkey2, 0) > 0:
                        break
                    t_b = tpl_base if bsz == tpl_base.shape[0] else resize_alpha_tpl(tpl_base, bsz)
                    a_b_ls = _fit_star_alpha_ls(cur, bx, by, bsz, t_b)
                    a_b_rob = _robust_star_alpha_est(cur, bx, by, t_b)
                    # When a dark seam/button placket splits the star, robust half-plane beats skewed LS!
                    a_b = a_b_rob if (a_b_rob >= 0.12 and float(b_det["ncc"]) >= 0.50) else (
                        min(a_b_ls, a_b_rob) if (a_b_rob > 0.04 and a_b_ls > 0.04) else max(a_b_ls, a_b_rob)
                    )
                    if a_b < 0.12:
                        break
                    peel_b = float(np.clip(a_b, 0.12, default_peak + 0.03))
                    cur, rb = _peel_alpha_raw(cur, bx, by, bsz, t_b, peel_b)
                    rb = cv2.dilate(rb, np.ones((3, 3), np.uint8), iterations=1)
                    global_ring[by:by + bsz, bx:bx + bsz] = np.maximum(global_ring[by:by + bsz, bx:bx + bsz], rb)
                    hits.append({"pass": passes_done, "x": bx, "y": by, "w": bsz, "h": bsz, "alpha": round(peel_b, 4), "ncc": round(float(b_det["ncc"]), 3), "role": "band_secondary"})
                    touched_boxes[bkey2] = 1
                    did_edit = True

        # Complex-background photo fallback: when busy wireframes/textures push NCC below 0.42,
        # confirm via 4-quadrant directed boundary-gradient collapse and peel cleanly without blurring!
        if (not is_video) and (not hits) and p_idx == 0 and cur_ncc < ncc_stop:
            cands = [detect_logo(cur, is_video=False, corner=corner), det]
            bv = None
            bv_ncc = cur_ncc
            for cd in cands:
                bv = _verify_boundary_star(cur, cd, tpl_base, max_alpha=max_allowed_alpha)
                if bv is not None:
                    bv_ncc = float(cd.get("ncc", cur_ncc))
                    break
            if bv is not None:
                vx, vy, vsz, va = bv
                if user_strength is not None and user_strength > 0:
                    va = float(user_strength)
                ts_v = tpl_base if vsz == tpl_base.shape[0] else resize_alpha_tpl(tpl_base, vsz)
                a_v = np.clip((ts_v / max(float(ts_v.max()), 1e-4)) * va, 0.0, 0.90)[:, :, None]
                pv = cur[vy:vy + vsz, vx:vx + vsz].astype(np.float32)
                cur[vy:vy + vsz, vx:vx + vsz] = np.clip(
                    np.round((pv - 255.0 * a_v) / np.maximum(1.0 - a_v, 1e-3)), 0, 255
                ).astype(np.uint8)
                hits.append({
                    "pass": passes_done, "x": vx, "y": vy, "w": vsz, "h": vsz,
                    "alpha": round(va, 4), "ncc": round(bv_ncc, 3), "role": "boundary_verified",
                })
                touched_boxes[(vx // 6, vy // 6, vsz // 6)] = 1
                converged = True
                break

        # Check convergence after pass edits!
        if cur_ncc < ncc_stop and (not did_edit or p_idx >= 1):
            converged = True
            break
        if not did_edit:
            converged = (cur_ncc < 0.50)
            break

        # Flush pending TELEA edge-ring polish before next recursive re-detection pass!
        if ring_px > 0.1 and global_ring.any():
            ys, xs = np.where(global_ring > 0)
            py0, py1 = max(0, int(ys.min()) - 8), min(h, int(ys.max()) + 9)
            px0, px1 = max(0, int(xs.min()) - 8), min(w, int(xs.max()) + 9)
            sub_bgr = cur[py0:py1, px0:px1, ::-1].copy()
            sub_m = global_ring[py0:py1, px0:px1]
            rad = min(4.2, max(1.5, float(ring_px) + (1.2 if highres_photo else 0.0)))
            cur[py0:py1, px0:px1] = cv2.inpaint(sub_bgr, sub_m, rad, cv2.INPAINT_TELEA)[:, :, ::-1]
            global_ring.fill(0)

    # Final verification score on the finished frame
    final_det = detect_logo(cur, is_video=is_video, corner=corner, search_window=(rx0, ry0, rx1, ry1))
    last_ncc = round(float(final_det["ncc"]), 3)
    converged = converged or (last_ncc < 0.48)
    return cur, {
        "passes": passes_done,
        "converged": bool(converged),
        "final_ncc": last_ncc,
        "hits": hits,
    }


def clean_multi_stars_frame(
    rgb: np.ndarray,
    anchor: Optional[Dict],
    is_video: bool = True,
    corner: str = "br",
    ring_px: float = 2.0,
    user_strength: Optional[float] = None,
    max_extra: int = 3,
    grain: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, List[Dict]]:
    """
    Removes ALL translucent Gemini / Flow sparkles in a single frame:
      1) Peels the locked static anchor FIRST with canonical alpha (never overshoots hands/seams!).
      2) Iteratively detects & peels ANY stacked or drifting baked-in image-to-video stars
         (e.g., Flow Omni/Veo clips generated from a watermarked Nano Banana frame!).
      3) Applies ONE single gentle TELEA edge-ring polish at the very end (zero double-blur!).
    """
    h, w = rgb.shape[:2]
    tpl_base = TEMPLATES["video" if is_video else "photo"]
    default_peak = float(user_strength) if (user_strength is not None and user_strength > 0) else (0.2927 if is_video else 0.2991)
    cur = rgb.copy()
    global_ring = np.zeros((h, w), dtype=np.uint8)
    band_pass_enabled = is_video and (corner in ("br", "bl"))
    hits: List[Dict] = []

    if anchor is not None and not anchor.get("studio_opaque", False):
        ax, ay, asz = int(anchor["x"]), int(anchor["y"]), int(min(anchor.get("w", 56), anchor.get("h", 56)))
        ax = max(0, min(w - asz, ax)); ay = max(0, min(h - asz, ay))
        a_tpl = tpl_base if asz == tpl_base.shape[0] else resize_alpha_tpl(tpl_base, asz)
        a_ls0 = _fit_star_alpha_ls(cur, ax, ay, asz, a_tpl)
        if a_ls0 >= 0.12 or user_strength:
            cur, r1 = _peel_alpha_raw(cur, ax, ay, asz, a_tpl, default_peak)
            global_ring[ay:ay + asz, ax:ax + asz] = np.maximum(global_ring[ay:ay + asz, ax:ax + asz], r1)
            hits.append({"x": ax, "y": ay, "w": asz, "h": asz, "alpha": round(default_peak, 4), "ncc": round(float(anchor.get("ncc", 0.9)), 3), "role": "anchor"})
    elif anchor is not None and anchor.get("studio_opaque", False):
        cur = remove_mark_from_frame(cur, anchor, is_video=is_video, method="inpaint_ns", ring_px=ring_px, grain=grain, rng=rng)
        return cur, [{"x": anchor["x"], "y": anchor["y"], "w": anchor["w"], "h": anchor["h"], "alpha": 1.0, "ncc": anchor.get("ncc", 1.0), "role": "studio_ns"}]

    # Expanded corner ROI catches drifting baked-in image-to-video stars sliding toward the edge!
    rx0, ry0, rx1, ry1 = _corner_roi(w, h, corner)
    if corner == "br":
        rx0, ry0 = int(w * 0.50), int(h * 0.62)
    elif corner == "bl":
        rx1, ry0 = int(w * 0.50), int(h * 0.62)
    elif corner == "tr":
        rx0, ry1 = int(w * 0.50), int(h * 0.38)
    elif corner == "tl":
        rx1, ry1 = int(w * 0.50), int(h * 0.38)

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for k in range(max_extra):
        det = detect_logo(cur, is_video=is_video, corner=corner, search_window=(rx0, ry0, rx1, ry1))
        if det["ncc"] < 0.60:
            break
        dx, dy, dsz = int(det["x"]), int(det["y"]), int(det["w"])
        t_s = tpl_base if dsz == tpl_base.shape[0] else resize_alpha_tpl(tpl_base, dsz)
        a_ls = _fit_star_alpha_ls(cur, dx, dy, dsz, t_s)
        if a_ls < 0.08 or a_ls > 0.45:
            break
        peel_a = float(np.clip(a_ls, 0.10, 0.34))
        cur, rk = _peel_alpha_raw(cur, dx, dy, dsz, t_s, peel_a)
        # Slightly wider ring on drifting extra stars to erase H.264 chroma ringing smoothly
        rk = cv2.dilate(rk, k5, iterations=1) if k == 0 else rk
        global_ring[dy:dy + dsz, dx:dx + dsz] = np.maximum(global_ring[dy:dy + dsz, dx:dx + dsz], rk)
        hits.append({"x": dx, "y": dy, "w": dsz, "h": dsz, "alpha": round(peel_a, 4), "ncc": round(float(det["ncc"]), 3), "role": f"extra{k + 1}"})

    # Single cropped TELEA edge-ring polish pass at the very end!
    if ring_px > 0.1 and global_ring.any():
        ys, xs = np.where(global_ring > 0)
        py0, py1 = max(0, int(ys.min()) - 8), min(h, int(ys.max()) + 9)
        px0, px1 = max(0, int(xs.min()) - 8), min(w, int(xs.max()) + 9)
        sub_bgr = cur[py0:py1, px0:px1, ::-1].copy()
        sub_m = global_ring[py0:py1, px0:px1]
        pol = cv2.inpaint(sub_bgr, sub_m, max(1.2, float(ring_px)), cv2.INPAINT_TELEA)[:, :, ::-1]
        cur[py0:py1, px0:px1] = pol

    return cur, hits


def resize_alpha_tpl(tpl: np.ndarray, size: int) -> np.ndarray:
    interp = cv2.INTER_AREA if size < tpl.shape[0] else cv2.INTER_CUBIC
    out = cv2.resize(tpl, (size, size), interpolation=interp).astype(np.float32)
    out = np.clip(out, 0.0, 0.90)
    out[out < 0.025] = 0.0
    return out


def estimate_alpha_peak(patch_rgb: np.ndarray, alpha_tpl: np.ndarray, default_peak: float) -> Tuple[float, bool]:
    """Only override canonical peak on very smooth backgrounds; detect opaque studio marks reliably."""
    bh, bw = patch_rgb.shape[:2]
    mb = np.zeros((bh, bw), dtype=bool)
    mb[:4, :] = True; mb[-4:, :] = True; mb[:, :4] = True; mb[:, -4:] = True
    b_std = float(patch_rgb[mb].std())
    b_mean = float(patch_rgb[mb].mean())
    bg = fit_bg_plane(patch_rgb, border=4)
    pf = patch_rgb.astype(np.float64)
    denom = np.maximum(20.0, 255.0 - bg)
    obs = ((pf - bg) / denom).mean(axis=2)
    core = alpha_tpl > (alpha_tpl.max() * 0.65)
    if core.sum() < 12 or b_std > 28.0 or b_mean > 235.0:
        return default_peak, False
    est = float(np.median(obs[core]))
    # Flat neutral studio grey with opaque white/rimmed sparkle
    is_studio_opaque = (b_std < 9.5 and 95 <= b_mean <= 220 and est > 0.55)
    # Only trust per-image alpha override on ultra-clean uniform backgrounds (prevents under-subtraction on textured edges!)
    if not is_studio_opaque and b_std < 6.5 and 0.24 <= est <= 0.48:
        return round(0.55 * default_peak + 0.45 * est, 4), False
    return default_peak, is_studio_opaque


def detect_logo(
    rgb: np.ndarray,
    is_video: bool = False,
    corner: str = "br",
    search_window: Optional[Tuple[int, int, int, int]] = None,
    fixed_size: Optional[int] = None,
) -> Dict:
    """Multi-scale high-pass NCC sparkle detector across any resolution."""
    h, w = rgb.shape[:2]
    tpl_base = TEMPLATES["video" if is_video else "photo"]
    default_peak = 0.2927 if is_video else 0.2991

    if search_window is not None:
        rx0, ry0, rx1, ry1 = search_window
        rx0 = max(0, rx0); ry0 = max(0, ry0)
        rx1 = min(w, rx1); ry1 = min(h, ry1)
    else:
        rx0, ry0, rx1, ry1 = _corner_roi(w, h, corner)

    roi_rgb = rgb[ry0:ry1, rx0:rx1]
    rh, rw = roi_rgb.shape[:2]
    gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)

    if fixed_size is not None:
        scales = [fixed_size]
    else:
        base_sz = max(28.0, min(w, h) * 0.080)
        mults = [0.55, 0.70, 0.85, 0.94, 1.0, 1.06, 1.15, 1.30, 1.55, 1.85, 2.20]
        native_sz = int(tpl_base.shape[0])
        scales = sorted({int(round(base_sz * m)) for m in mults} | {native_sz})
        scales = [s for s in scales if 24 <= s <= min(rw, rh) - 2]
        if not scales:
            scales = [max(16, min(rw, rh) - 4)]

    hp_k = max(11, int(round(scales[len(scales) // 2] * 0.33)) | 1)
    roi_hp = _highpass(gray, hp_k)

    best_score = -1.0
    best = (rx0, ry0, scales[0])

    for sz in scales:
        tpl_s = resize_alpha_tpl(tpl_base, sz)
        tpl_raw = (tpl_s / max(tpl_s.max(), 1e-4) * 255.0).astype(np.float32)
        tpl_hp = _highpass(tpl_raw, max(7, int(round(sz * 0.33)) | 1))
        if tpl_raw.std() < 1e-3 or tpl_hp.std() < 1e-3:
            continue
        res_hp = cv2.matchTemplate(roi_hp, tpl_hp, cv2.TM_CCOEFF_NORMED)
        res_raw = cv2.matchTemplate(gray, tpl_raw, cv2.TM_CCOEFF_NORMED)
        comb = 0.68 * res_hp + 0.32 * res_raw
        _, maxv, _, maxloc = cv2.minMaxLoc(comb)
        if maxv > best_score:
            best_score = float(maxv)
            best = (rx0 + int(maxloc[0]), ry0 + int(maxloc[1]), int(sz))

    bx, by, bsz = best
    # Clamp cleanly inside image bounds
    bx = max(0, min(w - bsz, bx))
    by = max(0, min(h - bsz, by))

    patch = rgb[by:by + bsz, bx:bx + bsz]
    alpha_s = resize_alpha_tpl(tpl_base, bsz)
    est_alpha, is_studio_opaque = estimate_alpha_peak(patch, alpha_s, default_peak)
    return {
        "x": int(bx),
        "y": int(by),
        "w": int(bsz),
        "h": int(bsz),
        "ncc": round(best_score, 3),
        "est_alpha": est_alpha,
        "studio_opaque": bool(is_studio_opaque),
        "img_w": w,
        "img_h": h,
    }


def remove_mark_from_frame(
    rgb: np.ndarray,
    box: Dict,
    is_video: bool = False,
    method: str = "auto",
    strength: Optional[float] = None,
    ring_px: float = 1.5,
    use_box_mask: bool = False,
    grain: bool = True,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """Zero-crop logo removal on a single RGB uint8 frame. Never alters dimensions."""
    out = rgb.copy()
    H, W = out.shape[:2]
    x = max(0, min(W - 4, int(box["x"])))
    y = max(0, min(H - 4, int(box["y"])))
    bw = max(4, min(W - x, int(box.get("w", box.get("size", 56)))))
    bh = max(4, min(H - y, int(box.get("h", box.get("size", 56)))))

    orig_p = out[y:y + bh, x:x + bw]
    pf = orig_p.astype(np.float64)

    eff_method = method
    if eff_method == "auto":
        if use_box_mask:
            eff_method = "inpaint_telea"
        elif box.get("studio_opaque", False):
            eff_method = "inpaint_ns"
        else:
            eff_method = "reverse_alpha"

    if rng is None:
        rng = np.random.default_rng(1234)

    if eff_method == "reverse_alpha" and not use_box_mask and abs(bw - bh) <= 2:
        sz = min(bw, bh)
        tpl_base = TEMPLATES["video" if is_video else "photo"]
        # Use exact 1:1 native template with zero resampling when size matches!
        if sz == tpl_base.shape[0]:
            a_s = tpl_base.copy()
        else:
            a_s = resize_alpha_tpl(tpl_base, sz)
        cur_max = float(a_s.max())
        default_peak = 0.2927 if is_video else 0.2991
        if strength is not None and strength > 0:
            target_peak = float(strength)
            a_scaled = np.clip(a_s * (target_peak / max(cur_max, 1e-4)), 0.0, 0.85)
        else:
            # Canonical exact pixel-calibrated template directly (zero under-subtraction on dark scenes!)
            if sz == tpl_base.shape[0] and abs(float(box.get("est_alpha", default_peak)) - default_peak) < 0.01:
                a_scaled = a_s
            else:
                target_peak = float(box.get("est_alpha", default_peak))
                a_scaled = np.clip(a_s * (target_peak / max(cur_max, 1e-4)), 0.0, 0.85)
        a_scaled[a_scaled < 0.025] = 0.0

        # Handle non-square safety if bw != bh by placing centered
        patch_sq = pf[:sz, :sz]
        a3 = a_scaled[:, :, None]
        rec = np.clip((patch_sq - a3 * 255.0) / np.maximum(0.25, 1.0 - a3), 0, 255).astype(np.uint8)

        rp = max(0.0, float(ring_px))
        if rp > 0.05:
            star_bin = (a_scaled > 0.04).astype(np.uint8) * 255
            k = 3 if rp <= 2.2 else 5
            kernel = np.ones((k, k), np.uint8)
            star_outer = cv2.dilate(star_bin, kernel, iterations=1)
            star_inner = cv2.erode(star_bin, kernel, iterations=1)
            ring_band = cv2.subtract(star_outer, star_inner)
            pol = cv2.inpaint(rec[:, :, ::-1], ring_band, max(1.0, rp), cv2.INPAINT_TELEA)[:, :, ::-1]
            if is_video:
                # Video H.264 chroma ring vanishes best with 100% Telea over the 2px ring
                final_sq = pol
            else:
                em = (ring_band[:, :, None] > 0).astype(np.float64) * 0.60
                final_sq = np.clip(rec * (1.0 - em) + pol * em, 0, 255).astype(np.uint8)
        else:
            final_sq = rec

        out[y:y + sz, x:x + sz] = final_sq
        return out

    # Inpaint mode (NS or TELEA) — either sparkle-shaped mask or custom rounded rectangle box mask!
    if use_box_mask:
        mask = np.zeros((bh, bw), dtype=np.uint8)
        pad = 2
        cv2.rectangle(mask, (pad, pad), (max(pad, bw - pad - 1), max(pad, bh - pad - 1)), 255, -1)
    else:
        tpl_base = TEMPLATES["video" if is_video else "photo"]
        a_s = cv2.resize(tpl_base, (bw, bh), interpolation=cv2.INTER_CUBIC)
        mask = cv2.dilate((a_s > 0.035).astype(np.uint8) * 255, np.ones((3, 3), np.uint8), iterations=1)

    algo = cv2.INPAINT_NS if eff_method == "inpaint_ns" else cv2.INPAINT_TELEA
    rad = max(2.0, min(6.0, float(ring_px) + 2.0))
    inp = cv2.inpaint(orig_p[:, :, ::-1], mask, rad, algo)[:, :, ::-1].astype(np.float64)

    if grain:
        ring_out = (cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0) & (mask == 0)
        if ring_out.sum() > 20:
            blur_o = cv2.GaussianBlur(orig_p, (5, 5), 1.0).astype(np.float64)
            gstd = min(2.8, float(np.std((pf[ring_out] - blur_o[ring_out]).mean(axis=1))))
            if gstd > 0.25:
                # Monochrome luminance grain (prevents RGB confetti on neutral grey studio backdrops!)
                lum_n = rng.normal(0.0, gstd, (bh, bw, 1))
                inp += lum_n

    m = (mask[:, :, None] > 0).astype(np.float64)
    out[y:y + bh, x:x + bw] = np.clip(inp * m + pf * (1.0 - m), 0, 255).astype(np.uint8)
    return out


def probe_media(path: Path) -> Dict:
    if is_zip_file(path):
        return inspect_zip(path)
    if is_image_file(path):
        with Image.open(path) as im:
            w, h = im.size
        return {"kind": "image", "width": w, "height": h, "fps": 0, "frames": 1, "duration": 0.0, "has_audio": False}
    cap = cv2.VideoCapture(str(path))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    dur = frames / max(fps, 0.01)
    return {"kind": "video", "width": w, "height": h, "fps": round(fps, 3), "frames": frames, "duration": round(dur, 3)}


def read_frame_rgb(path: Path, frame_idx: int = 0) -> np.ndarray:
    if is_image_file(path):
        return np.array(Image.open(path).convert("RGB"), dtype=np.uint8)
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = max(0, min(max(0, total - 1), int(frame_idx)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, bgr = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"Could not read frame {idx} from {path.name}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def rgb_to_data_url(rgb: np.ndarray, fmt: str = "JPEG", quality: int = 90) -> str:
    buf = io.BytesIO()
    im = Image.fromarray(rgb)
    if fmt.upper() == "PNG":
        im.save(buf, format="PNG")
        mime = "image/png"
    else:
        im.save(buf, format="JPEG", quality=quality)
        mime = "image/jpeg"
    return f"data:{mime};base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def make_zoom_compare(orig_rgb: np.ndarray, clean_rgb: np.ndarray, box: Dict, pad: int = 36) -> Dict:
    """
    Create a crisp 16:10 comparison crop centered on the cleaned watermark region
    so the UI preview fills its frame cleanly with zero black pillarbox bars.
    """
    H, W = orig_rgb.shape[:2]
    bw = int(box.get("w", 56))
    bh = int(box.get("h", 56))
    cx = int(box["x"]) + bw / 2.0
    cy = int(box["y"]) + bh / 2.0

    crop_w = int(round(max(bw + pad * 2.5, bh * 1.6 + pad * 2.0, 240)))
    crop_w = min(W, crop_w)
    crop_h = int(round(crop_w * 10.0 / 16.0))
    if crop_h > H:
        crop_h = H
        crop_w = min(W, int(round(crop_h * 16.0 / 10.0)))

    x0 = int(round(max(0, min(W - crop_w, cx - crop_w / 2.0))))
    y0 = int(round(max(0, min(H - crop_h, cy - crop_h / 2.0))))
    x1 = x0 + crop_w
    y1 = y0 + crop_h

    c_before = orig_rgb[y0:y1, x0:x1]
    c_after = clean_rgb[y0:y1, x0:x1]
    # Human-readable corner label
    if cx >= W * 0.5 and cy >= H * 0.5:
        corner_label = "Bottom right"
    elif cx < W * 0.5 and cy >= H * 0.5:
        corner_label = "Bottom left"
    elif cx >= W * 0.5 and cy < H * 0.5:
        corner_label = "Top right"
    else:
        corner_label = "Top left"
    return {
        "before_url": rgb_to_data_url(c_before, "PNG"),
        "after_url": rgb_to_data_url(c_after, "PNG"),
        "crop_w": int(crop_w),
        "crop_h": int(crop_h),
        "corner_label": corner_label,
    }


def _build_full_compare_url(rgb: np.ndarray, max_dim: int = 1280) -> str:
    h, w = rgb.shape[:2]
    if max(h, w) > max_dim:
        sc = max_dim / float(max(h, w))
        rgb = cv2.resize(rgb, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)
    return rgb_to_data_url(rgb, "JPEG", 88)


def process_image_file(
    src: Path,
    dst: Path,
    opts: Dict,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict:
    if cancel_check and cancel_check():
        raise JobCancelled("Cancelled")
    rgb = np.array(Image.open(src).convert("RGB"), dtype=np.uint8)
    manual = opts.get("manual_box")
    corner = opts.get("corner", "br")
    strength = opts.get("strength")
    if strength is not None:
        strength = float(strength)
    method = opts.get("method", "auto")
    ring_px = float(opts.get("ring_px", 2.0))
    grain = bool(opts.get("grain", True))
    max_passes = int(opts.get("max_passes", 6))

    if manual:
        box = dict(manual)
        use_box_mask = bool(opts.get("use_box_mask", True))
        clean = remove_mark_from_frame(
            rgb, box, is_video=False, method=method, strength=strength,
            ring_px=ring_px, use_box_mask=use_box_mask, grain=grain,
        )
        rec_meta = {"passes": 1, "converged": True, "final_ncc": 0.0, "hits": [box]}
    elif method in ("auto", "reverse_alpha"):
        anchor = detect_logo(rgb, is_video=False, corner=corner)
        box = anchor
        clean, rec_meta = recursive_clean_frame(
            rgb, anchor=anchor if (anchor["ncc"] >= 0.48 or rgb.shape[:2] == (756, 1344)) else None,
            is_video=False, corner=corner, ring_px=ring_px, user_strength=strength,
            max_passes=max_passes, grain=grain,
        )
        if rec_meta["hits"]:
            h0 = rec_meta["hits"][0]
            box = {**anchor, "x": int(h0["x"]), "y": int(h0["y"]), "w": int(h0["w"]), "h": int(h0["h"]), "est_alpha": float(h0.get("alpha", anchor["est_alpha"]))}
    else:
        box = detect_logo(rgb, is_video=False, corner=corner)
        clean = remove_mark_from_frame(
            rgb, box, is_video=False, method=method, strength=strength,
            ring_px=ring_px, use_box_mask=False, grain=grain,
        )
        rec_meta = {"passes": 1, "converged": True, "final_ncc": box["ncc"], "hits": [box]}

    if cancel_check and cancel_check():
        raise JobCancelled("Cancelled")

    tmp_dst = dst.with_name(f".{dst.stem}.{uuid.uuid4().hex[:8]}.tmp{dst.suffix.lower()}")
    out_ext = src.suffix.lower()
    if out_ext in (".jpg", ".jpeg"):
        Image.fromarray(clean).save(tmp_dst, format="JPEG", quality=96)
    elif out_ext == ".webp":
        Image.fromarray(clean).save(tmp_dst, format="WEBP", quality=95)
    else:
        Image.fromarray(clean).save(tmp_dst, format="PNG")
    os.replace(tmp_dst, dst)
    return {
        "kind": "image",
        "width": rgb.shape[1],
        "height": rgb.shape[0],
        "box": box,
        "frames": 1,
        "recursive": rec_meta,
        "zoom": make_zoom_compare(rgb, clean, box),
        "full_before_url": _build_full_compare_url(rgb, 1100),
        "full_after_url": _build_full_compare_url(clean, 1100),
        "out_bytes": dst.stat().st_size,
    }


def process_video_file(
    src: Path,
    dst: Path,
    opts: Dict,
    progress_cb: Optional[Callable[[Dict], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict:
    cap = cv2.VideoCapture(str(src))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))

    corner = opts.get("corner", "br")
    track_mode = opts.get("track_mode", "auto_track")  # auto_track | auto_lock | manual
    method = opts.get("method", "auto")
    ring_px = float(opts.get("ring_px", 2.5))
    crf = int(opts.get("crf", 14))
    grain = bool(opts.get("grain", True))
    user_strength = opts.get("strength")
    user_strength = float(user_strength) if user_strength is not None else None
    manual_box = opts.get("manual_box")
    use_box_mask = bool(opts.get("use_box_mask", False)) if not manual_box else bool(opts.get("use_box_mask", True))

    # Sample frames across the FULL video (catches intro-only / fading Veo stars + static Veo text wordmarks!)
    veo_info = None
    if manual_box and track_mode == "manual":
        anchor = dict(manual_box)
        anchor.setdefault("ncc", 1.0)
        anchor.setdefault("est_alpha", 0.2927)
        anchor.setdefault("studio_opaque", False)
    else:
        sample_idxs = sorted({min(total - 1, int(round(total * p))) for p in (0.04, 0.14, 0.28, 0.42, 0.56, 0.70, 0.82, 0.92)})
        dets = []
        veo_samples = []
        veo_n = min(total, 24)
        veo_idxs = sorted({min(total - 1, int(round(k * (total - 1) / max(1, veo_n - 1)))) for k in range(veo_n)})
        for si in sorted(set(sample_idxs) | set(veo_idxs)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, si)
            ok, bgr = cap.read()
            if not ok:
                continue
            if si in veo_idxs:
                veo_samples.append(bgr)
            if si in sample_idxs:
                d = detect_logo(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), is_video=True, corner=corner)
                if d["ncc"] >= 0.55:
                    dets.append(d)
        if dets:
            sizes = [int(d["w"]) for d in dets]
            mode_sz = max(set(sizes), key=sizes.count)
            aligned = [d for d in dets if int(d["w"]) == mode_sz]
            ax_m = int(round(float(np.median([d["x"] for d in aligned]))))
            ay_m = int(round(float(np.median([d["y"] for d in aligned]))))
            anchor = {
                "x": ax_m, "y": ay_m, "w": mode_sz, "h": mode_sz,
                "ncc": round(float(np.median([d["ncc"] for d in aligned])), 3),
                "est_alpha": 0.2927,
                "studio_opaque": any(d.get("studio_opaque", False) for d in aligned),
            }
        else:
            anchor = {"x": max(0, w - 148), "y": max(0, h - 148), "w": 56, "h": 56, "ncc": 0.0, "est_alpha": 0.2927, "studio_opaque": False}
        if method in ("auto", "reverse_alpha", "inpaint_ns", "inpaint_telea") and not use_box_mask:
            veo_info = detect_veo_wordmark(veo_samples, corner=corner)

    # Reset stream to frame 0 for exact frame-by-frame processing!
    # Write to a unique temporary file in the same directory and atomically os.replace() on success
    # so concurrent jobs or early reads can NEVER interleave moov/mdat atoms and corrupt an MP4!
    tmp_dst = dst.with_name(f".{dst.stem}.{uuid.uuid4().hex[:8]}.tmp{dst.suffix}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    cmd = [
        str(FFMPEG_PATH), "-y", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-",
        "-i", str(src), "-map", "0:v:0", "-map", "1:a?",
        "-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
        "-c:a", "copy", "-movflags", "+faststart",
        str(tmp_dst),
    ]
    stderr_f = tempfile.TemporaryFile()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=stderr_f)

    rng = np.random.default_rng(2026)
    ax, ay, asz = int(anchor["x"]), int(anchor["y"]), int(anchor["w"])
    px, py = ax, ay
    trace: List[List] = []
    zoom_sample = None
    t_start = time.time()
    fi = 0
    locked_hits = 0
    extra_stars_frames = 0
    skipped_clean_frames = 0

    try:
        while True:
            if cancel_check and cancel_check():
                proc.terminate()
                raise JobCancelled("Cancelled")
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            if track_mode == "manual" and manual_box:
                cur_box = dict(anchor)
                clean_rgb = remove_mark_from_frame(
                    rgb, cur_box, is_video=True, method=method, strength=user_strength,
                    ring_px=ring_px, use_box_mask=use_box_mask, grain=grain, rng=rng,
                )
                ncc = 1.0
                stars_on_frame = 1
            elif track_mode in ("auto_multi", "auto_track", "auto_recursive") and method in ("auto", "reverse_alpha") and not use_box_mask:
                clean_rgb, rmeta = recursive_clean_frame(
                    rgb, anchor=anchor if anchor["ncc"] >= 0.48 else None, is_video=True, corner=corner, ring_px=ring_px,
                    user_strength=user_strength, max_passes=int(opts.get("max_passes", 6)),
                    grain=grain, rng=rng,
                )
                hits = rmeta["hits"]
                stars_on_frame = len(hits)
                if stars_on_frame > 1:
                    extra_stars_frames += 1
                if hits:
                    cur_box = {"x": hits[0]["x"], "y": hits[0]["y"], "w": hits[0]["w"], "h": hits[0]["h"]}
                    ncc = float(rmeta["final_ncc"])
                    locked_hits += 1
                else:
                    cur_box = {"x": ax, "y": ay, "w": asz, "h": asz}
                    ncc = float(rmeta["final_ncc"])
                    skipped_clean_frames += 1
            elif track_mode == "auto_lock":
                cur_box = dict(anchor)
                clean_rgb = remove_mark_from_frame(
                    rgb, cur_box, is_video=True, method=method, strength=user_strength,
                    ring_px=ring_px, use_box_mask=use_box_mask, grain=grain, rng=rng,
                )
                ncc = anchor["ncc"]
                locked_hits += 1
                stars_on_frame = 1
            else:
                # Single-star local tracking fallback (for inpaint_telea / inpaint_ns modes)
                pad_s = 28
                sw = (px - pad_s, py - pad_s, px + asz + pad_s, py + asz + pad_s)
                det = detect_logo(rgb, is_video=True, corner=corner, search_window=sw, fixed_size=asz)
                ncc = float(det["ncc"])
                if ncc >= 0.58:
                    px, py = int(det["x"]), int(det["y"])
                    locked_hits += 1
                elif ncc >= 0.42:
                    px = int(round(0.5 * px + 0.5 * det["x"]))
                    py = int(round(0.5 * py + 0.5 * det["y"]))
                    locked_hits += 1
                else:
                    px, py = ax, ay
                cur_box = {
                    "x": px, "y": py, "w": asz, "h": asz,
                    "ncc": ncc, "est_alpha": anchor["est_alpha"], "studio_opaque": anchor.get("studio_opaque", False),
                }
                clean_rgb = remove_mark_from_frame(
                    rgb, cur_box, is_video=True, method=method, strength=user_strength,
                    ring_px=ring_px, use_box_mask=use_box_mask, grain=grain, rng=rng,
                )
                stars_on_frame = 1

            # Apply automatic static Veo wordmark removal if detected across video frames!
            out_bgr = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2BGR)
            if veo_info is not None:
                vx0, vy0, vx1, vy1, vmask = veo_info
                out_bgr[vy0:vy1, vx0:vx1] = cv2.inpaint(out_bgr[vy0:vy1, vx0:vx1], vmask, 3, cv2.INPAINT_NS)
                if fi == min(12, total // 2):
                    clean_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)

            if fi == min(12, total // 2):
                zoom_sample = make_zoom_compare(rgb, clean_rgb, cur_box)
            proc.stdin.write(out_bgr.tobytes())
            trace.append([fi, int(cur_box["x"]), int(cur_box["y"]), int(cur_box["w"]), round(ncc, 3), stars_on_frame])
            fi += 1

            if progress_cb and (fi % 4 == 0 or fi == total or fi == 1):
                elapsed = max(0.01, time.time() - t_start)
                cur_fps = fi / elapsed
                eta = (total - fi) / max(cur_fps, 0.1)
                progress_cb({
                    "frame": fi,
                    "total": total,
                    "pct": round(min(100.0, fi * 100.0 / total), 1),
                    "fps": round(cur_fps, 1),
                    "eta_s": round(max(0.0, eta), 1),
                    "x": int(cur_box["x"]),
                    "y": int(cur_box["y"]),
                    "size": int(cur_box["w"]),
                    "ncc": round(ncc, 3),
                    "extra_frames": extra_stars_frames,
                })
    finally:
        cap.release()
        if proc.stdin:
            proc.stdin.close()
    ret = proc.wait()
    stderr_f.seek(0)
    stderr = stderr_f.read().decode("utf-8", errors="ignore")
    stderr_f.close()
    if ret != 0:
        if tmp_dst.exists():
            tmp_dst.unlink(missing_ok=True)
        raise RuntimeError(f"FFmpeg encode failed: {stderr[-400:]}")
    if not tmp_dst.exists() or tmp_dst.stat().st_size < 1024:
        raise RuntimeError("FFmpeg produced an empty output file.")
    os.replace(tmp_dst, dst)

    return {
        "kind": "video",
        "width": w,
        "height": h,
        "fps": round(fps, 3),
        "frames": fi,
        "locked_hits": locked_hits,
        "extra_stars_frames": extra_stars_frames,
        "skipped_clean_frames": skipped_clean_frames,
        "veo_text_removed": bool(veo_info is not None),
        "anchor": anchor,
        "zoom": zoom_sample,
        "trace_sample": trace[::max(1, len(trace) // 60)],
        "out_bytes": dst.stat().st_size,
        "elapsed_s": round(time.time() - t_start, 2),
    }


def export_resolution_variant(clean_src: Path, quality: str = "original") -> Path:
    """
    Create (or return cached) aspect-ratio-safe resolution variant:
      quality: 'original' | '1080' | '720' | '480'
    Never crops or stretches (scales short side for both 16:9 landscape and 9:16 vertical clips!).
    Supports images, videos, and ZIP archives of mixed cleaned media.
    """
    q = str(quality or "original").lower().rstrip("p")
    if q not in VALID_QUALITIES or q == "original":
        return clean_src

    target_p = int(q)
    out_path = clean_src.with_name(f"{clean_src.stem}_{target_p}p{clean_src.suffix.lower()}")
    if out_path.exists() and out_path.stat().st_size > 256 and out_path.stat().st_mtime >= clean_src.stat().st_mtime:
        return out_path

    tmp_out = out_path.with_name(f".{out_path.stem}.{uuid.uuid4().hex[:8]}.tmp{out_path.suffix.lower()}")

    if is_image_file(clean_src):
        with Image.open(clean_src) as im:
            rgb = im.convert("RGB")
            nw, nh = _short_side_dims(rgb.width, rgb.height, target_p)
            resized = rgb if (nw, nh) == (rgb.width, rgb.height) else rgb.resize((nw, nh), Image.Resampling.LANCZOS)
            ext = clean_src.suffix.lower()
            if ext in (".jpg", ".jpeg"):
                resized.save(tmp_out, format="JPEG", quality=95, optimize=True)
            elif ext == ".webp":
                resized.save(tmp_out, format="WEBP", quality=94)
            else:
                resized.save(tmp_out, format="PNG")
        os.replace(tmp_out, out_path)
        return out_path

    if is_video_file(clean_src):
        cap = cv2.VideoCapture(str(clean_src))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        nw, nh = _short_side_dims(w, h, target_p)
        cmd = [
            str(FFMPEG_PATH), "-y", "-hide_banner", "-loglevel", "error",
            "-i", str(clean_src),
            "-vf", f"scale={nw}:{nh}:flags=lanczos,setsar=1",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "copy", "-movflags", "+faststart",
            str(tmp_out),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not tmp_out.exists():
            tmp_out.unlink(missing_ok=True)
            raise RuntimeError(f"Resolution export failed: {res.stderr[-300:]}")
        os.replace(tmp_out, out_path)
        return out_path

    if is_zip_file(clean_src):
        work_dir = Path(tempfile.mkdtemp(prefix="spotclean_zres_", dir=str(clean_src.parent)))
        try:
            with zipfile.ZipFile(clean_src, "r") as z_in, zipfile.ZipFile(tmp_out, "w") as z_out:
                for info in z_in.infolist():
                    if _is_junk_zip_member(info.filename):
                        continue
                    ext = Path(info.filename).suffix.lower()
                    raw_fp = work_dir / f"in_{uuid.uuid4().hex[:6]}{ext}"
                    with z_in.open(info) as src_f, raw_fp.open("wb") as dst_f:
                        shutil.copyfileobj(src_f, dst_f)
                    if ext in IMG_EXTS or ext in VID_EXTS:
                        scaled_fp = export_resolution_variant(raw_fp, q)
                        ctype = zipfile.ZIP_STORED if ext in VID_EXTS else zipfile.ZIP_DEFLATED
                        z_out.write(scaled_fp, arcname=info.filename, compress_type=ctype)
                    else:
                        z_out.write(raw_fp, arcname=info.filename, compress_type=zipfile.ZIP_DEFLATED)
            os.replace(tmp_out, out_path)
            return out_path
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)
            if tmp_out.exists():
                tmp_out.unlink(missing_ok=True)

    return clean_src


def process_zip_file(
    src_zip: Path,
    dst_zip: Path,
    opts: Dict,
    progress_cb: Optional[Callable[[Dict], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> Dict:
    """
    Safely extract, recursively clean every image & video inside a ZIP archive,
    and pack cleaned outputs into dst_zip atomically with live overall percentage progress.
    """
    t0 = time.time()
    work_dir = Path(tempfile.mkdtemp(prefix="spotclean_zip_", dir=str(dst_zip.parent)))
    tmp_zip = dst_zip.with_name(f".{dst_zip.stem}.{uuid.uuid4().hex[:8]}.tmp.zip")
    extract_root = (work_dir / "src").resolve()
    out_root = (work_dir / "out").resolve()
    extract_root.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)

    cleaned_images = 0
    cleaned_videos = 0
    failed_items: List[str] = []
    first_zoom = None

    try:
        items: List[Tuple[str, Path]] = []
        with zipfile.ZipFile(src_zip, "r") as zf:
            for info in zf.infolist():
                if _is_junk_zip_member(info.filename):
                    continue
                ext = Path(info.filename).suffix.lower()
                if ext not in IMG_EXTS and ext not in VID_EXTS:
                    continue
                dest = (extract_root / info.filename).resolve()
                try:
                    dest.relative_to(extract_root)
                except ValueError:
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as sf, dest.open("wb") as df:
                    shutil.copyfileobj(sf, df)
                items.append((info.filename, dest))

        total_n = len(items)
        if total_n == 0:
            raise RuntimeError("No supported photos or videos found inside this ZIP file.")

        cleaned_pairs: List[Tuple[str, Path]] = []
        for idx, (rel_name, in_fp) in enumerate(items):
            if cancel_check and cancel_check():
                raise JobCancelled("Cancelled")
            out_fp = (out_root / rel_name).resolve()
            out_fp.parent.mkdir(parents=True, exist_ok=True)

            base_pct = (idx / total_n) * 96.0
            span_pct = (1.0 / total_n) * 96.0

            def _item_progress(msg: str, frac: float = 0.0):
                if not progress_cb:
                    return
                pct = round(min(97.0, base_pct + span_pct * max(0.0, min(1.0, frac))), 1)
                elapsed = max(0.05, time.time() - t0)
                eta = (elapsed * (100.0 - pct) / max(pct, 1.0)) if pct > 3.0 else 0.0
                progress_cb({
                    "frame": idx + 1,
                    "total": total_n,
                    "done_files": idx,
                    "total_files": total_n,
                    "current_file": Path(rel_name).name,
                    "stage": msg,
                    "pct": pct,
                    "fps": 0.0,
                    "eta_s": round(max(0.0, eta), 1),
                })

            try:
                if is_image_file(in_fp):
                    _item_progress(f"Cleaning photo {idx + 1}/{total_n}", 0.25)
                    res_i = process_image_file(in_fp, out_fp, opts, cancel_check=cancel_check)
                    cleaned_images += 1
                    cleaned_pairs.append((rel_name, out_fp))
                else:
                    def _vcb(p: Dict):
                        _item_progress(f"Cleaning video {idx + 1}/{total_n} ({p['frame']}/{p['total']}f)", p["pct"] / 100.0)
                    res_v = process_video_file(in_fp, out_fp, opts, progress_cb=_vcb, cancel_check=cancel_check)
                    cleaned_videos += 1
                    cleaned_pairs.append((rel_name, out_fp))
            except JobCancelled:
                raise
            except Exception as ex:
                failed_items.append(f"{rel_name}: {str(ex)[:80]}")

        if not cleaned_pairs:
            raise RuntimeError("Could not clean any file in the ZIP archive.")

        if progress_cb:
            progress_cb({"frame": total_n, "total": total_n, "done_files": total_n, "total_files": total_n, "current_file": dst_zip.name, "stage": "Packing ZIP", "pct": 98.0, "fps": 0.0, "eta_s": 0.5})

        with zipfile.ZipFile(tmp_zip, "w") as z_out:
            for rel_name, fp in cleaned_pairs:
                ctype = zipfile.ZIP_STORED if is_video_file(fp) else zipfile.ZIP_DEFLATED
                z_out.write(fp, arcname=rel_name, compress_type=ctype)
        os.replace(tmp_zip, dst_zip)

        return {
            "kind": "zip",
            "width": 0,
            "height": 0,
            "frames": len(cleaned_pairs),
            "total_input": total_n,
            "images_cleaned": cleaned_images,
            "videos_cleaned": cleaned_videos,
            "members_cleaned": [r for r, _ in cleaned_pairs][:40],
            "failed_items": failed_items,
            "zoom": None,
            "out_bytes": dst_zip.stat().st_size,
            "elapsed_s": round(time.time() - t0, 2),
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
        if tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)


def resolution_options(kind: str, w: int, h: int) -> List[Dict]:
    """Return accurate resolution metadata (including exact WxH and upscale flag)."""
    opts = [{"q": "original", "label": "Original", "dims": f"{w}×{h}" if (w and h) else "Source size", "upscale": False}]
    if kind == "zip":
        for p in (1080, 720, 480):
            opts.append({"q": str(p), "label": f"{p}p", "dims": f"Short side {p}px", "upscale": False})
        return opts
    src_short = min(w, h) if (w and h) else 0
    for p in (1080, 720, 480):
        nw, nh = _short_side_dims(w, h, p) if (w and h) else (0, 0)
        is_up = bool(src_short and p > src_short)
        opts.append({
            "q": str(p),
            "label": f"{p}p",
            "dims": f"{nw}×{nh}" if (nw and nh) else f"{p}p",
            "upscale": is_up,
        })
    return opts


def pack_batch_zip(paths_and_names: List[Tuple[Path, str]], dst_zip: Path) -> Path:
    """Atomically pack multiple cleaned outputs into a single downloadable ZIP."""
    tmp_zip = dst_zip.with_name(f".{dst_zip.stem}.{uuid.uuid4().hex[:8]}.tmp.zip")
    seen = {}
    try:
        with zipfile.ZipFile(tmp_zip, "w") as z_out:
            for fp, arc in paths_and_names:
                if not fp.exists():
                    continue
                name = arc
                if name in seen:
                    seen[name] += 1
                    st, ex = Path(name).stem, Path(name).suffix
                    name = f"{st}_{seen[name]}{ex}"
                else:
                    seen[name] = 0
                ctype = zipfile.ZIP_STORED if is_video_file(fp) else zipfile.ZIP_DEFLATED
                z_out.write(fp, arcname=name, compress_type=ctype)
        os.replace(tmp_zip, dst_zip)
        return dst_zip
    finally:
        if tmp_zip.exists():
            tmp_zip.unlink(missing_ok=True)
