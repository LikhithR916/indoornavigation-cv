# AI-Powered Indoor Navigation System

A modular Python 3.11 and Streamlit computer-vision indoor navigation application that builds 3D maps and navigation graphs from walkthrough videos, recognizes room signage with OCR, calibrates metric scale, localizes the user in 6-DoF from camera frames, and displays shortest A\* routes on interactive **2D** and **3D ("video game" style)** maps.

---

## Implemented Capabilities (Verified Status)

- **Swappable SLAM / SfM Interface (`modules/slam/`)**:
  - `BaseMapper` abstraction (`build_map`, `localize`, `save_map_artifacts`, `load_map_artifacts`).
  - **Default Engine (`PyColmapMapper`)**: Windows-native `pycolmap` incremental Structure-from-Motion with Laplacian blur filtering, optical-flow motion keyframe sampling, ORB loop-closure candidate pairing, tracking-loss segment detection, and 2D–3D `solvePnPRansac` localization.
  - **Optional WSL2 Adapter (`StellaVSLAMMapper`)**: Subprocess adapter for Stella-VSLAM inside WSL2 Ubuntu (disabled/skipped cleanly when not compiled in WSL2).
- **Camera Calibration (`modules/calibration.py`)**:
  - OpenCV checkerboard calibration (`findChessboardCorners` + `cornerSubPix` + `calibrateCamera`) saved per camera profile in SQLite.
  - Documented HFOV=65° pinhole fallback (`is_calibrated=False`) with persistent accuracy warnings.
- **Metric Scale Calibration (`modules/scale.py`)**:
  - Automatic printed ArUco marker detection & multi-view corner triangulation (`DICT_4X4_50`, `4X4_100`, `5X5_100`, `6X6_250`, `APRILTAG_36H11`).
  - Manual two-point real-distance calibration and independent scale-error validation.
  - Every UI distance explicitly states **`metres (calibrated)`** or **`relative units (uncalibrated)`**.
- **Video → Map Pipeline (`modules/video_pipeline.py`, `modules/map_builder.py`, `modules/door_detector.py`)**:
  - RANSAC ground-plane estimation and Z-up alignment (`Z = 0` floor).
  - Top-down 2D occupancy grid (projected wall points + walked corridor).
  - Visual doorway/entrance detection (CPU doorframe geometry + optional SegFormer ADE20K `"door"` segmentation) clustered in 3D across keyframes.
  - Automatic navigation graph generation (entrance, corridor waypoints, turns/junctions, loop-closure merges, OCR room attachments, and detected doorways) tagged `node_source="auto"`, `confirmed=False` until reviewed by an Admin.
  - Multi-floor graph linking via Admin-tagged `stairs`, `elevator`, `escalator`, and `ramp` transitions.
- **Room Number / Signage OCR (`modules/ocr.py`)**:
  - EasyOCR CPU backend selected on Windows Python 3.11 (compatible with `opencv-python-headless 5.1` + `numpy 2.4`; `PaddleOCRBackend` pluggable).
  - Configurable per-building regex patterns, multi-frame spatial clustering & confidence voting, 3D sign positioning, Admin review/confirm workflow, and a built-in keyframe ground-truth labelling & precision/recall/F1 evaluation tool.
- **Live 6-DoF Camera Localization & Real-Time Routing (`modules/live_localizer.py`, `modules/realtime_nav.py`, `modules/indoor_map.py`, `modules/guidance.py`, `modules/qr_anchor.py`, `modules/audio_guidance.py`)**:
  - Top-k ORB retrieval → 2D–3D `cv2.solvePnPRansac` → optional live OCR node-boosting cue & 4-stage QR code anchor fallback (`cv2.QRCodeDetector`) → strict low-confidence rejection with manual start-location fallback → confidence-weighted EMA + hysteresis temporal filter (`TemporalPoseFilter`).
  - Continuous real-time modes in **Navigate Indoor Map**: `Live Camera Stream (Real-Time)` (`streamlit-webrtc` / OpenCV webcam polling) and `Real-Time Auto-Walk Playback` over uploaded video via `@st.fragment` HUD + live 2D/3D pose & route updates.
  - Admissible A\* routing (enforced by unit tests), Dijkstra, Yen's K-shortest alternatives, nearest-facility quick shortcuts (`Nearest Exit`, `Nearest Elevator`, `Nearest Restroom`), `accessible_only`, `avoid_stairs`, and `disabled` edge filtering.
  - Turn-by-turn metric instructions, calibrated walking ETA & estimated step counts (`n/a (uncalibrated)` when uncalibrated), browser Web Speech TTS voice guidance, Web Audio earcons & Sonic Compass, deviation detection, auto-rerouting, arrival detection, and 1-click navigation history CSV export.
  - Separate local obstacle warning layer (YOLO, optional SegFormer & Depth Anything V2 — warning only, relative proximity only).
- **2D & 3D Maps + Interactive Editor (`modules/vis_2d.py`, `modules/vis_3d.py`, `modules/components/map_editor/`)**:
  - Interactive 2D HTML5 Canvas (occupancy grid, trajectory, route, heading arrow, pan/zoom, floor filter).
  - 3D Three.js "game-style" walkthrough (downsampled point cloud, extruded walls, floor grid, 3D room billboards, glowing A\* tube, user avatar arrow, Orbit + Follow-User camera).
  - Bidirectional drag-and-drop 2D Admin Map Editor (move nodes, click-connect edges, merge duplicates, confirm auto nodes).
- **Security, Persistence & Background Jobs (`modules/auth.py`, `modules/security.py`, `modules/migrations.py`, `modules/jobs.py`, `modules/storage.py`)**:
  - Argon2id password hashing and backend-enforced `admin` vs `user` RBAC.
  - Upload validation (extension, size limits, header magic bytes, path-traversal protection).
  - Versioned SQLite migrations, foreign keys, indexes, `.zip` full backup export/import, and `ThreadPoolExecutor` background job queue with progress + cancel.

---

## Architecture

```mermaid
flowchart TB
    V["Walkthrough Video + Checkerboard / ArUco"] --> VP["Video Pipeline<br/>(Blur + Motion Keyframes)"]
    VP --> SLAM["BaseMapper<br/>(PyColmapMapper / optional Stella-VSLAM)"]
    SLAM --> SC["Scale & Floor Alignment<br/>(ArUco / 2-Point + RANSAC Z-up)"]
    SC --> MB["Map Builder<br/>(2D Occupancy Grid + Auto Graph)"]
    SLAM --> OCR["Room Signage OCR<br/>(EasyOCR + Regex + Voting + 3D)"]
    OCR --> MB
    MB --> DB["SQLite (migrations + RBAC) +<br/>Disk Artifacts (data/maps/)"]
    CAM["Live Camera / Video Frame"] --> LOC["LiveCameraLocalizer<br/>(ORB + PnP + OCR Cue + Hysteresis)"]
    DB --> LOC
    LOC --> RT["IndoorMap & Guidance<br/>(Admissible A* / Dijkstra / Yen)"]
    RT --> V2D["2D Interactive Canvas"]
    RT --> V3D["3D Three.js Walkthrough"]
    CAM --> OBS["Separate Local Obstacle Layer<br/>(YOLO / SegFormer / Depth Warning Only)"]
```

---

## How to Record a Good Mapping Walkthrough Video

1. **Camera Calibration First (Recommended):** Print a 9×6 checkerboard, capture 8–15 varied-angle photos with the exact phone/camera lens you will walk with, and calibrate in **Video Mapping & Calibration → 1. Camera Calibration**. Avoid digital zoom or wide-angle lens switching mid-video.
2. **Walk Slowly & Steadily:** Walk at roughly half normal pace (~0.5–0.8 m/s). Pause briefly (~1 s) at corridor turns and junctions; turn slowly so consecutive frames keep 60%+ visual overlap.
3. **Lighting & Signage:** Keep indoor lights on; avoid pointing directly into bright windows. Face room number signs squarely for 1–2 seconds as you pass them so OCR can read and triangulate them cleanly.
4. **Loop Closure:** Revisit your starting lobby/corridor or close a loop if possible—this reduces drift during bundle adjustment and lets the graph generator detect junction loops automatically.
5. **Metric Scale:** Either place a printed **ArUco marker** (`DICT_4X4_50`, e.g. 20 cm × 20 cm) flat on a wall/stand visible across multiple frames during the walk, **or** measure 2 real distances with a tape measure (one to calibrate, one held-out to check scale error).

---

## Installation (Windows 11 + Python 3.11)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Optional local obstacle vision models (YOLO, SegFormer, Depth Anything V2) and WebRTC:

```powershell
pip install -r requirements-vision.txt
pip install -r requirements-live.txt
```

### Optional WSL2 / Docker Setup for Real-Time Stella-VSLAM

The app runs natively on Windows Python 3.11 using `PyColmapMapper`. If you optionally want real-time SLAM via Stella-VSLAM in WSL2 Ubuntu 24.04:
1. Allocate sufficient WSL2 memory (e.g. `%USERPROFILE%\.wslconfig` with `memory=6GB`, `swap=4GB`) before compiling C++ dependencies (`OpenCV`, `Eigen3`, `g2o`, `FBoW`, `stella_vslam`).
2. Build `stella_vslam` with `make -j2` inside `/opt/stella_vslam/build/` in your `Ubuntu` WSL2 distro so `run_video_slam` is executable at `/opt/stella_vslam/build/run_video_slam`.
3. `StellaVSLAMMapper.is_available()` will automatically detect the binary.

---

## Admin & User Guides

### Running the App

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

### Running on a Mobile Phone (Real Physical Walk)

Mobile browsers require **HTTPS** for live camera (`WebRTC`), rear-lens selection, Web Speech voice guidance, and compass/accelerometer sensors:

```powershell
.\.venv\Scripts\python.exe scripts\start_mobile_https.py
```

1. Ensure your laptop and phone are on the same Wi-Fi (and allow TCP port `8501` in Windows Firewall if prompted).
2. Scan the terminal QR code (or open `https://<YOUR_LAN_IP>:8501` on iPhone Safari / Android Chrome) and accept the local self-signed certificate prompt once (or use HTTPS reverse-proxy/Tailscale Serve/Caddy in production for zero certificate warning).
3. In **Navigate Indoor Map**, pick **Live Camera Stream (Real-Time)** → **Rear Camera (`environment`)**, tap **Enable Phone Sensors** for compass/pedometer tracking, and uncheck **Enable YOLO detection** in the sidebar for faster CPU frame rates (`~3-4 FPS`). Use **+1 Step Forward / +3 Steps Forward** if walking past featureless blank walls between visual anchors.

1. **Role Selection Landing Page (Academic Demo Mode):** Launch directly into the Blue & White workspace selector (**Enter Admin Workspace** or **Enter User Workspace** — no password gate by default; `modules/auth.py` preserves backend Argon2id + RBAC enforcement for production deployment).
2. **Admin Workflow:**
   - **Admin Dashboard:** View generated maps, published maps, uploaded walkthrough videos, locations, and navigation activity.
   - **Upload Video & Generate Map:** Preview walkthrough videos (`st.video`), track uploads in `walkthrough_videos`, run ORB + SfM (`PyColmapMapper`) + RANSAC Z-up alignment + OCR + doorway detection, calibrate scale (ArUco or two-point real distance), and publish directly.
   - **Interactive Map Editor & Saved Maps:** Open directly into the 2D drag-and-drop map editor, add/edit nodes & edges, publish/unpublish maps so users only see verified floors, export/import `.json`/`.zip` backups, and delete maps with two-step confirmation.
3. **User Workflow:**
   - **Available Indoor Maps:** Browse only **Published** building maps with live graph previews and click **Start Navigation**.
   - **Indoor Navigation & Live Camera:** Choose live camera (`WebRTC` rear/front lens, browser camera photo with graceful permission-error guidance, webcam snapshot, or video playback) or Manual Starting Location, search a destination, use **Start / Pause / Resume / Stop** controls, and follow **A\*** turn-by-turn cues (`Move straight`, `Turn left`, `Turn right`, `Destination ahead`, `You have reached your destination`) on the 2D and 3D Blue & White maps.

---

## Reproducible Deployment (Docker)

> Do not deploy publicly without setting strong credentials and reviewing network exposure.

1. Copy `.env.example` to `.env` and set `INDNAV_ADMIN_USER` / `INDNAV_ADMIN_PASSWORD`.
2. Build and run with a persistent `/app/data` volume and built-in `/_stcore/health` check:

```powershell
docker build -t indoor-navigation:latest .
docker run -d --name indoor-nav -p 8501:8501 --env-file .env -v indnav_data:/app/data indoor-navigation:latest
```

---

## Testing & Benchmarks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\ruff.exe check app.py config.py modules scripts tests
.\.venv\Scripts\black.exe --check app.py config.py modules scripts tests
.\.venv\Scripts\mypy.exe app.py config.py modules
```

Benchmark scripts:
- OCR CPU benchmark: `.\.venv\Scripts\python.exe scripts\benchmark_ocr.py`
- Held-out localization benchmark: `.\.venv\Scripts\python.exe scripts\benchmark_localization.py --env-id <ENV> --map-id <MAP> --manifest heldout.json`

---

## Known Limitations

- **Offline SfM vs Real-Time Mapping:** `PyColmapMapper` processes walkthrough videos offline on CPU (~1–4 minutes depending on keyframe count); live 6-DoF localization then runs per-frame via ORB + `solvePnPRansac`.
- **Textureless & Repetitive Corridors:** Plain white walls, severe motion blur, or extreme lighting changes between mapping and testing can trigger localization rejection (intended behavior to prevent false positions; use manual fallback or add multi-angle reference frames).
- **Monocular Scale Drift:** Without an ArUco marker or two-point physical measurement, map distances remain in relative uncalibrated units.
- **Obstacle Layer Is Warning-Only:** Monocular YOLO / SegFormer / Depth Anything V2 provides relative image-plane warnings and is not a calibrated metric collision-avoidance system.
