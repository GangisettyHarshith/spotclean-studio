"""
100% Offline Local Web Server for Gemini / Flow Logo Tracer & Remover Studio.
Zero external packages required (uses Python stdlib ThreadingHTTPServer + engine.py).
Serves on http://127.0.0.1:8765
"""
from __future__ import annotations
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict

import engine

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
JOBS_DIR = APP_DIR / "jobs"
JOBS_DIR.mkdir(parents=True, exist_ok=True)
PORT = int(os.environ.get("LOGO_REMOVER_PORT", "8765"))

ASSETS: Dict[str, Dict] = {}
JOBS: Dict[str, Dict] = {}
LOCK = threading.Lock()
VARIANT_LOCKS: Dict[str, threading.Lock] = {}
BATCH_DIR = JOBS_DIR / "_batches"
BATCH_DIR.mkdir(parents=True, exist_ok=True)

mimetypes.add_type("font/woff2", ".woff2")
APP_VERSION = "2.1.0"


def _is_loopback(addr: str) -> bool:
    return addr in ("127.0.0.1", "::1", "localhost") or str(addr).startswith("::ffff:127.")


def _get_variant_lock(key: str) -> threading.Lock:
    with LOCK:
        lk = VARIANT_LOCKS.get(key)
        if lk is None:
            lk = threading.Lock()
            VARIANT_LOCKS[key] = lk
        return lk


def _send_404(h: BaseHTTPRequestHandler):
    path_only = urllib.parse.urlparse(h.path).path
    is_api_or_asset = (
        path_only.startswith("/api/")
        or path_only.startswith("/media/")
        or path_only.startswith("/assets/")
    )
    if not is_api_or_asset:
        html = (
            "<!doctype html><html lang='en'><head><meta charset='utf-8'/>"
            "<meta name='viewport' content='width=device-width,initial-scale=1'/>"
            "<title>404: Page not found | SpotClean Studio</title>"
            "<style>body{font-family:system-ui,sans-serif;background:#faf9f7;color:#141313;"
            "display:grid;place-items:center;min-height:100vh;margin:0;padding:24px;text-align:center}"
            "a{display:inline-block;margin-top:16px;padding:12px 22px;border-radius:12px;"
            "background:#c81e2b;color:#fdfcfb;text-decoration:none;font-weight:700}</style></head>"
            "<body><main><h1>Page not found</h1><p>This link doesn't exist in SpotClean Studio.</p>"
            "<a href='/'>Back to SpotClean uploader</a></main></body></html>"
        ).encode("utf-8")
        h.send_response(404)
        h.send_header("Content-Type", "text/html; charset=utf-8")
        h.send_header("Content-Length", str(len(html)))
        h.end_headers()
        h.wfile.write(html)
        return
    _send_json(h, 404, {"error": "Not found"})


def _safe_name(name: str) -> str:
    name = Path(name).name
    name = re.sub(r"[^A-Za-z0-9._\-\u0c00-\u0c7f ]+", "_", name).strip()
    return name or "media.bin"


def _send_json(h: BaseHTTPRequestHandler, code: int, data: Dict):
    raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
    h.send_response(code)
    h.send_header("Content-Type", "application/json; charset=utf-8")
    h.send_header("Content-Length", str(len(raw)))
    h.send_header("Cache-Control", "no-store")
    h.end_headers()
    h.wfile.write(raw)


def _send_file(h: BaseHTTPRequestHandler, fp: Path, as_download: bool = False):
    if not fp.exists() or not fp.is_file():
        _send_json(h, 404, {"error": "File not found"})
        return
    size = fp.stat().st_size
    ctype, _ = mimetypes.guess_type(str(fp))
    ctype = ctype or "application/octet-stream"
    range_hdr = h.headers.get("Range")
    if range_hdr and range_hdr.startswith("bytes="):
        parts = range_hdr.replace("bytes=", "").split("-")
        start = int(parts[0]) if parts[0] else 0
        end = int(parts[1]) if len(parts) > 1 and parts[1] else size - 1
        end = min(end, size - 1)
        length = end - start + 1
        h.send_response(206)
        h.send_header("Content-Type", ctype)
        h.send_header("Accept-Ranges", "bytes")
        h.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        h.send_header("Content-Length", str(length))
        h.end_headers()
        with fp.open("rb") as f:
            f.seek(start)
            left = length
            while left > 0:
                chunk = f.read(min(65536, left))
                if not chunk:
                    break
                h.wfile.write(chunk)
                left -= len(chunk)
        return
    h.send_response(200)
    h.send_header("Content-Type", ctype)
    h.send_header("Accept-Ranges", "bytes")
    h.send_header("Content-Length", str(size))
    if as_download:
        h.send_header("Content-Disposition", f'attachment; filename="{fp.name}"')
    h.end_headers()
    with fp.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.wfile.write(chunk)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # Keep console clean!

    def _read_json(self) -> Dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path
        qs = urllib.parse.parse_qs(parsed.query)

        if path == "/" or path == "/index.html":
            return _send_file(self, STATIC_DIR / "index.html")
        if path == "/robots.txt":
            host = self.headers.get("Host") or f"127.0.0.1:{PORT}"
            scheme = "https" if "https" in (self.headers.get("X-Forwarded-Proto", "")) else "http"
            raw = f"User-agent: *\nAllow: /\nSitemap: {scheme}://{host}/sitemap.xml\n".encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if path == "/sitemap.xml":
            host = self.headers.get("Host") or f"127.0.0.1:{PORT}"
            scheme = "https" if "https" in (self.headers.get("X-Forwarded-Proto", "")) else "http"
            xml = (
                '<?xml version="1.0" encoding="UTF-8"?>\n'
                '<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'
                f'  <url><loc>{scheme}://{host}/</loc><changefreq>weekly</changefreq><priority>1.0</priority></url>\n'
                '</urlset>\n'
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/xml; charset=utf-8")
            self.send_header("Content-Length", str(len(xml)))
            self.end_headers()
            self.wfile.write(xml)
            return
        if path == "/favicon.svg":
            svg = (
                b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
                b'<rect width="32" height="32" rx="6" fill="#FAF9F7"/>'
                b'<path d="M6 13V6h7M19 6h7v7M6 19v7h7" fill="none" stroke="#141313" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>'
                b'<path d="M19 26h7v-7M19 19l6.5 6.5" fill="none" stroke="#C81E2B" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>'
                b'</svg>'
            )
            self.send_response(200)
            self.send_header("Content-Type", "image/svg+xml")
            self.send_header("Content-Length", str(len(svg)))
            self.send_header("Cache-Control", "public, max-age=86400")
            self.end_headers()
            self.wfile.write(svg)
            return
        if path == "/api/health":
            return _send_json(self, 200, {
                "ok": True,
                "version": APP_VERSION,
                "platform": sys.platform,
                "is_local": _is_loopback(self.client_address[0]),
                "ffmpeg": str(engine.FFMPEG_PATH),
                "assets": len(ASSETS),
                "img_exts": sorted(engine.IMG_EXTS),
                "vid_exts": sorted(engine.VID_EXTS),
                "zip_exts": sorted(engine.ZIP_EXTS),
            })
        if path == "/api/assets":
            with LOCK:
                items = [
                    {k: v for k, v in a.items() if k != "path"}
                    for a in ASSETS.values()
                ]
            return _send_json(self, 200, {"assets": items})
        if path.startswith("/api/job/"):
            jid = path.split("/api/job/", 1)[1]
            with LOCK:
                j = JOBS.get(jid)
            if not j:
                return _send_json(self, 404, {"error": "Job not found"})
            return _send_json(self, 200, j)
        if path.startswith("/media/orig/"):
            aid = path.split("/media/orig/", 1)[1]
            with LOCK:
                a = ASSETS.get(aid)
            return _send_file(self, Path(a["path"])) if a else _send_json(self, 404, {"error": "Missing"})
        if path.startswith("/media/out/"):
            jid = path.split("/media/out/", 1)[1]
            dl = qs.get("dl", ["0"])[0] == "1"
            quality = (qs.get("q", ["original"])[0] or "original").lower().rstrip("p")
            with LOCK:
                j = JOBS.get(jid)
            if not j or not j.get("out_path"):
                return _send_json(self, 404, {"error": "Output not ready"})
            base_fp = Path(j["out_path"])
            vlock = _get_variant_lock(f"{jid}:{quality}")
            try:
                with vlock:
                    target_fp = engine.export_resolution_variant(base_fp, quality)
            except Exception as ex:
                return _send_json(self, 500, {"error": str(ex)})
            return _send_file(self, target_fp, as_download=dl)
        if path.startswith("/media/batch/"):
            bid = Path(path.split("/media/batch/", 1)[1]).name
            fp = (BATCH_DIR / bid).resolve()
            if fp.parent != BATCH_DIR.resolve() or not fp.is_file():
                return _send_json(self, 404, {"error": "Batch archive not found"})
            return _send_file(self, fp, as_download=True)
        if path == "/templates/star_preview.png":
            return _send_file(self, engine.TPL_DIR / "star_preview.png")
        if path.startswith("/assets/"):
            rel = urllib.parse.unquote(path.split("/assets/", 1)[1]).lstrip("/\\")
            assets_dir = (STATIC_DIR / "assets").resolve()
            fp = (assets_dir / rel).resolve()
            try:
                fp.relative_to(assets_dir)
            except ValueError:
                return _send_404(self)
            if not fp.is_file():
                return _send_404(self)
            return _send_file(self, fp)
        return _send_404(self)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/upload":
            raw_name = urllib.parse.unquote(self.headers.get("X-Filename", "upload.bin"))
            safe = _safe_name(raw_name)
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return _send_json(self, 400, {"error": "Empty upload"})
            aid = uuid.uuid4().hex[:10]
            ad = JOBS_DIR / aid
            ad.mkdir(parents=True, exist_ok=True)
            dst = ad / safe
            left = length
            with dst.open("wb") as f:
                while left > 0:
                    chunk = self.rfile.read(min(1024 * 256, left))
                    if not chunk:
                        break
                    f.write(chunk)
                    left -= len(chunk)
            if not (engine.is_image_file(dst) or engine.is_video_file(dst) or engine.is_zip_file(dst)):
                all_exts = ", ".join(sorted(e.lstrip(".").upper() for e in (engine.IMG_EXTS | engine.VID_EXTS | engine.ZIP_EXTS)))
                return _send_json(self, 400, {"error": f"Unsupported file type ({dst.suffix or 'unknown'}). Supported: {all_exts}."})
            meta = engine.probe_media(dst)
            if meta["kind"] == "zip":
                if meta["zip_stats"]["total"] == 0:
                    return _send_json(self, 400, {"error": "This ZIP contains no supported photos or videos."})
                prev = engine.extract_zip_preview_rgb(dst)
                det = {"x": 0, "y": 0, "w": 0, "h": 0, "ncc": 1.0, "est_alpha": 0.29, "studio_opaque": False}
                frame0_url = engine.rgb_to_data_url(prev, "JPEG", 84) if prev is not None else ""
            else:
                rgb0 = engine.read_frame_rgb(dst, 0)
                det = engine.detect_logo(rgb0, is_video=(meta["kind"] == "video"), corner="br")
                frame0_url = engine.rgb_to_data_url(rgb0, "JPEG", 90)
            info = {
                "id": aid,
                "name": safe,
                "path": str(dst),
                "size_bytes": dst.stat().st_size,
                **meta,
                "detected": det,
                "frame0_url": frame0_url,
            }
            with LOCK:
                ASSETS[aid] = info
            return _send_json(self, 200, {k: v for k, v in info.items() if k != "path"})

        if path == "/api/detect":
            body = self._read_json()
            aid = body.get("asset_id")
            corner = body.get("corner", "br")
            fidx = int(body.get("frame_idx", 0))
            with LOCK:
                a = ASSETS.get(aid)
            if not a:
                return _send_json(self, 404, {"error": "Asset not found"})
            rgb = engine.read_frame_rgb(Path(a["path"]), fidx)
            det = engine.detect_logo(rgb, is_video=(a["kind"] == "video"), corner=corner)
            return _send_json(self, 200, {
                "frame_idx": fidx,
                "detected": det,
                "frame_url": engine.rgb_to_data_url(rgb, "JPEG", 90),
            })

        if path == "/api/preview":
            body = self._read_json()
            aid = body.get("asset_id")
            fidx = int(body.get("frame_idx", 0))
            with LOCK:
                a = ASSETS.get(aid)
            if not a:
                return _send_json(self, 404, {"error": "Asset not found"})
            is_vid = a["kind"] == "video"
            rgb = engine.read_frame_rgb(Path(a["path"]), fidx)
            manual = body.get("manual_box")
            if manual:
                box = dict(manual)
                use_box_mask = bool(body.get("use_box_mask", True))
            else:
                box = engine.detect_logo(rgb, is_video=is_vid, corner=body.get("corner", "br"))
                use_box_mask = False
            st = body.get("strength")
            st = float(st) if (st is not None and str(st).strip() != "") else None
            method = body.get("method", "auto")
            ring_px = float(body.get("ring_px", 2.5 if is_vid else 1.5))
            grain = bool(body.get("grain", True))
            if not manual and method in ("auto", "reverse_alpha"):
                clean, rmeta = engine.recursive_clean_frame(
                    rgb, anchor=box if (box["ncc"] >= 0.48 or (not is_vid and rgb.shape[:2] == (756, 1344))) else None,
                    is_video=is_vid, corner=body.get("corner", "br"),
                    ring_px=ring_px, user_strength=st,
                    max_passes=int(body.get("max_passes", 6)), grain=grain,
                )
                stars_removed = len(rmeta["hits"])
            else:
                clean = engine.remove_mark_from_frame(
                    rgb, box, is_video=is_vid, method=method,
                    strength=st, ring_px=ring_px,
                    use_box_mask=use_box_mask, grain=grain,
                )
                rmeta = {"passes": 1, "converged": True, "final_ncc": box.get("ncc", 0.0), "hits": [box]}
                stars_removed = 1
            return _send_json(self, 200, {
                "box": box,
                "stars_removed": stars_removed,
                "recursive": rmeta,
                "zoom": engine.make_zoom_compare(rgb, clean, box),
                "frame_after_url": engine.rgb_to_data_url(clean, "JPEG", 92),
            })

        if path == "/api/process":
            body = self._read_json()
            aid = body.get("asset_id")
            with LOCK:
                a = ASSETS.get(aid)
                if not a:
                    return _send_json(self, 404, {"error": "Asset not found"})
                # Prevent duplicate concurrent jobs writing to the exact same output file!
                for existing in JOBS.values():
                    if existing.get("asset_id") == aid and existing.get("status") == "running":
                        return _send_json(self, 200, {"job_id": existing["id"], "reused": True})
            jid = uuid.uuid4().hex[:10]
            src = Path(a["path"])
            out_dir = JOBS_DIR / aid / "out"
            out_dir.mkdir(parents=True, exist_ok=True)
            dst = out_dir / f"{src.stem}_clean{src.suffix.lower()}"
            opts = {
                "corner": body.get("corner", "br"),
                "track_mode": body.get("track_mode", "auto_recursive"),
                "method": body.get("method", "auto"),
                "strength": float(body["strength"]) if body.get("strength") not in (None, "", "auto") else None,
                "ring_px": float(body.get("ring_px", 2.5 if a["kind"] == "video" else 1.5)),
                "crf": int(body.get("crf", 14)),
                "grain": bool(body.get("grain", True)),
                "max_passes": int(body.get("max_passes", 6)),
                "manual_box": body.get("manual_box"),
                "use_box_mask": bool(body.get("use_box_mask", False)),
            }
            with LOCK:
                JOBS[jid] = {
                    "id": jid, "asset_id": aid, "name": src.name, "kind": a["kind"],
                    "status": "running", "pct": 0.0, "frame": 0, "total": a["frames"],
                    "fps": 0.0, "eta_s": 0.0, "x": 0, "y": 0, "size": 0, "ncc": 0.0,
                    "out_name": dst.name, "out_path": "", "error": "", "result": None,
                }

            def worker():
                try:
                    def cb(p):
                        with LOCK:
                            JOBS[jid].update(p)
                    def chk():
                        with LOCK:
                            return JOBS[jid].get("cancel", False)

                    if a["kind"] == "image":
                        cb({"pct": 25.0, "stage": "Analyzing photo", "frame": 1, "total": 1})
                        res = engine.process_image_file(src, dst, opts, cancel_check=chk)
                        res["qualities"] = engine.resolution_options("image", res["width"], res["height"])
                        with LOCK:
                            JOBS[jid].update({
                                "status": "done", "pct": 100.0, "frame": 1, "total": 1,
                                "stage": "Ready to download",
                                "out_path": str(dst), "result": res,
                                "x": res["box"]["x"], "y": res["box"]["y"],
                                "size": res["box"]["w"], "ncc": res["box"].get("ncc", 1.0),
                            })
                    elif a["kind"] == "zip":
                        res = engine.process_zip_file(src, dst, opts, progress_cb=cb, cancel_check=chk)
                        res["qualities"] = engine.resolution_options("zip", 0, 0)
                        with LOCK:
                            JOBS[jid].update({
                                "status": "done", "pct": 100.0, "stage": "ZIP ready to download",
                                "out_path": str(dst), "result": res,
                            })
                    else:
                        res = engine.process_video_file(src, dst, opts, progress_cb=cb, cancel_check=chk)
                        res["qualities"] = engine.resolution_options("video", res["width"], res["height"])
                        with LOCK:
                            JOBS[jid].update({
                                "status": "done", "pct": 100.0, "stage": "Video ready to download",
                                "out_path": str(dst), "result": res,
                            })
                except engine.JobCancelled:
                    with LOCK:
                        JOBS[jid].update({"status": "cancelled", "error": "", "stage": "Cancelled"})
                except Exception as e:
                    msg = str(e)
                    is_cancel = "cancelled" in msg.lower()
                    with LOCK:
                        JOBS[jid].update({
                            "status": "cancelled" if is_cancel else "error",
                            "error": "" if is_cancel else msg,
                            "stage": "Cancelled" if is_cancel else "Failed",
                        })

            threading.Thread(target=worker, daemon=True).start()
            return _send_json(self, 200, {"job_id": jid})

        if path == "/api/cancel":
            body = self._read_json()
            jid = body.get("job_id")
            with LOCK:
                j = JOBS.get(jid)
                if not j:
                    return _send_json(self, 404, {"ok": False, "status": "not_found"})
                if j.get("status") in ("done", "error", "cancelled"):
                    return _send_json(self, 200, {"ok": True, "status": j["status"]})
                j["cancel"] = True
                j["stage"] = "Cancelling..."
            return _send_json(self, 200, {"ok": True, "status": "cancelling"})

        if path == "/api/prepare":
            body = self._read_json()
            jid = body.get("job_id")
            quality = (body.get("quality", "original") or "original").lower().rstrip("p")
            with LOCK:
                j = JOBS.get(jid)
            if not j or not j.get("out_path"):
                return _send_json(self, 404, {"error": "Output not ready"})
            base_fp = Path(j["out_path"])
            vlock = _get_variant_lock(f"{jid}:{quality}")
            try:
                with vlock:
                    target_fp = engine.export_resolution_variant(base_fp, quality)
                return _send_json(self, 200, {
                    "ok": True,
                    "filename": target_fp.name,
                    "bytes": target_fp.stat().st_size,
                    "url": f"/media/out/{jid}?q={urllib.parse.quote(quality)}&dl=1",
                })
            except Exception as ex:
                return _send_json(self, 500, {"error": str(ex)})

        if path == "/api/download_batch":
            body = self._read_json()
            jids = body.get("job_ids") or []
            pairs = []
            with LOCK:
                for jid in jids:
                    j = JOBS.get(jid)
                    if j and j.get("status") == "done" and j.get("out_path"):
                        pairs.append((Path(j["out_path"]), j.get("out_name") or Path(j["out_path"]).name))
            if not pairs:
                return _send_json(self, 400, {"error": "No cleaned files ready to bundle."})
            zip_name = f"spotclean_batch_{uuid.uuid4().hex[:8]}.zip"
            dst_zip = BATCH_DIR / zip_name
            try:
                engine.pack_batch_zip(pairs, dst_zip)
                return _send_json(self, 200, {"ok": True, "filename": zip_name, "bytes": dst_zip.stat().st_size, "url": f"/media/batch/{zip_name}"})
            except Exception as ex:
                return _send_json(self, 500, {"error": str(ex)})

        if path == "/api/open_folder":
            if not _is_loopback(self.client_address[0]):
                return _send_json(self, 403, {"error": "Open folder is only available when running directly on this computer."})
            body = self._read_json()
            jid = body.get("job_id")
            target = JOBS_DIR
            with LOCK:
                j = JOBS.get(jid)
                if j and j.get("out_path"):
                    target = Path(j["out_path"]).parent
            try:
                if sys.platform == "win32":
                    os.startfile(str(target))
                elif sys.platform == "darwin":
                    subprocess.Popen(["open", str(target)])
                else:
                    subprocess.Popen(["xdg-open", str(target)])
            except Exception as e:
                return _send_json(self, 500, {"error": f"Could not open folder: {e}"})
            return _send_json(self, 200, {"ok": True, "path": str(target)})

        return _send_404(self)


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    pid_file = APP_DIR / ".spotclean.pid"
    port_file = APP_DIR / ".spotclean.port"
    try:
        pid_file.write_text(str(os.getpid()), encoding="ascii")
        port_file.write_text(str(PORT), encoding="ascii")
    except OSError:
        pass
    url = f"http://127.0.0.1:{PORT}"
    print(f"======================================================")
    print(f"  SpotClean Studio - Offline Watermark Remover")
    print(f"  Running 100% locally at: {url}")
    print(f"  FFmpeg: {engine.FFMPEG_PATH}")
    print(f"  Press Ctrl+C to stop.")
    print(f"======================================================")
    if os.environ.get("NO_BROWSER") != "1":
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down cleanly...")
    finally:
        srv.server_close()
        try:
            if pid_file.exists() and pid_file.read_text(encoding="ascii").strip() == str(os.getpid()):
                pid_file.unlink(missing_ok=True)
                port_file.unlink(missing_ok=True)
        except OSError:
            pass


if __name__ == "__main__":
    main()
