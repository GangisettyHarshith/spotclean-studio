# SpotClean Studio

Offline, **zero-crop** watermark remover for **Gemini, Google Flow, and Veo** photos, videos, and `.zip` batches.

- **Auto-detects photo, video, or ZIP** — drop or paste (`Ctrl+V` / `Cmd+V`) `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.mp4`, `.mov`, `.mkv`, `.webm`, `.avi`, `.m4v`, or `.zip`.
- **Instant multi-pass cleanup** — starts automatically on drop, tracks live percentage progress, clears primary, drifting, and bottom-band stars plus tiny static `Veo` corner text, and skips star-free frames to avoid dark ghosts.
- **Zero crop & zero audio loss** — preserves original framing, frame count, and audio (`-c:a copy`), writing to temp files first so cancelled runs never corrupt outputs.
- **Flexible downloads** — export **Original**, **1080p**, **720p**, or **480p** with aspect ratio locked for both `16:9` landscape and `9:16` vertical clips, plus **Download all (ZIP)** for multi-file queues.
- **100% local & private** — binds strictly to `http://127.0.0.1:8765`, self-hosts fonts locally (`archivo-latin-var.woff2`), and makes zero external cloud uploads or tracking requests.

---

## Install & Run (Pick Your OS)

<details open>
<summary><b>Windows (PowerShell)</b></summary>

### First-Time Install

```powershell
git clone https://github.com/GangisettyHarshith/spotclean-studio.git spotclean
cd spotclean
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

What `setup.ps1` does automatically:
1. Checks Python 3 (install if missing: `winget install Python.Python.3.11`).
2. Creates a local `.venv\` inside this folder and installs `opencv-python`, `numpy`, and `pillow`.
3. Checks for **FFmpeg** (photos work immediately; for videos install once: `winget install Gyan.FFmpeg`).
4. Installs the global **`run-watermark`** command into `%USERPROFILE%\.local\bin` and adds it to your User `PATH` (no admin rights required).

### Update After `git pull`

```powershell
cd spotclean
git pull
powershell -ExecutionPolicy Bypass -File .\setup.ps1
```

### Run From Any Folder

```powershell
run-watermark                                   # Start server + open browser UI
run-watermark -Clean "C:\path\to\file_or_dir"   # Headless batch clean (no browser)
run-watermark -Port 9000                        # Custom port
run-watermark -Stop                             # Stop running server
```

> **Tip:** You can also double-click `Start_Logo_Remover.bat`, or press `Win + R` and run `run-watermark`.
> If `run-watermark` is not recognized right after setup, open a new PowerShell window to reload `PATH`.

</details>

<details>
<summary><b>macOS / Linux (Terminal)</b></summary>

### First-Time Install

```bash
git clone https://github.com/GangisettyHarshith/spotclean-studio.git spotclean
cd spotclean
chmod +x setup.sh && ./setup.sh
```

What `setup.sh` does automatically:
1. Checks Python 3 (macOS: `brew install python` · Ubuntu/Debian: `sudo apt install python3 python3-venv`).
2. Creates a local `.venv/` inside this folder and installs `opencv-python`, `numpy`, and `pillow`.
3. Checks for **FFmpeg** (macOS: `brew install ffmpeg` · Ubuntu/Debian: `sudo apt install ffmpeg`).
4. Installs the global **`run-watermark`** command into `~/.local/bin` and adds it to `~/.zshrc` (or `~/.bashrc`) if needed.

Reload your shell once if `~/.local/bin` was just added:

```bash
source ~/.zshrc   # macOS / Zsh  (or: source ~/.bashrc on Linux / Bash)
```

### Update After `git pull`

```bash
cd spotclean
git pull
./setup.sh
```

### Run From Any Folder

```bash
run-watermark                                 # Start server + open browser UI
run-watermark --clean /path/to/file_or_dir    # Headless batch clean (no browser)
run-watermark --port 9000                     # Custom port
run-watermark --stop                          # Stop running server
```

</details>

---

## How to Use

### Option 1 — Web UI (Recommended)
1. Run **`run-watermark`** from any terminal (opens `http://127.0.0.1:8765`).
2. **Drop a photo, video, or `.zip` pack** (or press `Ctrl+V` / `Cmd+V` to paste a screenshot).
3. Cleanup starts automatically with a live percentage ring and **Cancel** support.
4. When finished, drag the **Before / After** wipe directly across the image (or toggle **Zoom / Full** — videos play with audio in **Full** mode). ZIP uploads show a cleaned/skipped summary list.
5. Click **Original**, **1080p**, **720p**, or **480p** (each shows exact pixel dimensions and marks upscaled options clearly). Multi-file queues also expose **Download all (ZIP)**.
6. *(Optional)* Expand **Adjust corner or mark manually** to pick a corner (`BR` / `BL` / `TR` / `TL` / `Full`), drag a custom box with mouse or touch, choose a cleanup style, or toggle background grain.

### Option 2 — Command Line (No Browser)
Pass a single image, single video, or a folder — originals are never modified:

```powershell
# Single file -> saves clip_clean.mp4 in the same folder
run-watermark -Clean "C:\path\to\clip.mp4"

# Folder -> saves all cleaned files in C:\path\to\my_clips_clean\ (same filenames)
run-watermark -Clean "C:\path\to\my_clips"
```

For custom output path or tuning flags, call the CLI directly:

```bash
python recursive_clean_cli.py "my_clips/" --out "cleaned_clips/" --corner br --max-passes 6 --ring-px 2.0
```

Flags: `--out` · `--corner br|bl|tr|tl|full` · `--max-passes 6` · `--ring-px 2.0`.

> **Note:** CLI folder mode processes top-level images and videos (not nested subfolders or `.zip` archives). For `.zip` packs, use the Web UI.

---

## Requirements

| Requirement | Needed For | Install |
| --- | --- | --- |
| **Python 3.10+** | Core engine & local web server | Windows: `winget install Python.Python.3.11` · Mac: `brew install python` |
| **FFmpeg** | Video export (photos work without it) | Windows: `winget install Gyan.FFmpeg` · Mac: `brew install ffmpeg` · Linux: `sudo apt install ffmpeg` |
| `opencv-python`, `numpy`, `pillow` | Image/video processing (`requirements.txt`) | Installed automatically by `setup.ps1` / `setup.sh` |

You can also override the FFmpeg executable path via the `FFMPEG_PATH` environment variable.

---

## Privacy & Security

- **Localhost only:** The server binds to `127.0.0.1` (loopback). It is not exposed to your LAN or the public internet.
- **Zero external requests:** Fonts, icons, images, and processing all run offline with no cloud uploads, cookies, or analytics.
- **Safe repo defaults:** `.gitignore` blocks `.venv/`, `jobs/`, `batches/`, `qc/`, `.spotclean.pid`/`.port`, `.env*`, and stray media/ZIP files so local outputs never mix into the repo.

---

## Project Structure

```text
watermark_remover_app/
├── engine.py                # Zero-crop cleaner, multi-pass tracker, fading-star guard, Veo text removal
├── server.py                # Offline stdlib HTTP server (127.0.0.1:8765)
├── recursive_clean_cli.py   # Headless CLI for single files or folders
├── static/
│   ├── index.html           # SpotClean Studio v2.1.0 web UI
│   └── assets/              # Self-hosted Archivo font, studio images, OG card & proof pair
├── templates/               # Calibrated sparkle templates (photo 62px / video 56px)
├── setup.ps1                # One-shot Windows installer + `run-watermark` command
├── setup.sh                 # One-shot macOS / Linux installer + `run-watermark` command
├── Start_Logo_Remover.bat   # Portable Windows double-click launcher
├── requirements.txt         # Python dependencies
├── .gitignore               # Blocks venv, caches, secrets, user media & dev scratch scripts
└── README.md                # Setup, usage & privacy guide
```

---

## Troubleshooting

<details>
<summary><b>Windows: <code>run-watermark</code> is not recognized</b></summary>

Close and reopen PowerShell / VS Code terminal to reload `PATH`, or re-run `powershell -ExecutionPolicy Bypass -File .\setup.ps1 -Force`.
</details>

<details>
<summary><b>macOS / Linux: <code>run-watermark: command not found</code></b></summary>

Run `source ~/.zshrc` (or `source ~/.bashrc`), or re-run `./setup.sh --force`.
</details>

<details>
<summary><b>Port 8765 already in use</b></summary>

Use another port: `run-watermark -Port 9000` (Windows) or `run-watermark --port 9000` (macOS/Linux).
</details>

<details>
<summary><b>Videos fail to export</b></summary>

Verify FFmpeg is installed and visible (`ffmpeg -version`), or set `FFMPEG_PATH`. Photos do not require FFmpeg.
</details>

---

## Credits

Built by **[Designpuram](https://designpuram.netlify.app/)** · Instagram: **[@designpuram](https://www.instagram.com/designpuram/)**
