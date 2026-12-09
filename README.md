# AI-Powered Indoor Navigation System

A modular Python and Streamlit indoor navigation application combining **image-based visual localization (ORB feature matching)**, **weighted graph-based indoor mapping & routing (A\* and Dijkstra)**, **SQLite persistence**, and **camera-based local obstacle avoidance** (YOLO, optional SegFormer semantic segmentation, optional Depth Anything V2 relative depth, and occupancy-grid pathfinding).

The system is general-purpose and works across any indoor building type — shopping malls, hospitals, airports, railway stations, colleges and universities, offices, hotels, museums, warehouses, and other indoor facilities.

---

## Key Features

### 1. Building-Scale Indoor Mapping & Routing
- **Multi-Environment Management**: Register and manage multiple indoor buildings of any type with persistent SQLite storage (`data/navigation.db`).
- **Location Registry**: Add rooms, corridors, junctions, entrances, elevators, stairs, escalators, gates, wards, counters, and other waypoints with floor levels, categories, descriptions, and optional 2D `(x, y)` coordinates.
- **Weighted Graph Connections**: Connect locations via corridors, doors, junctions, hallways, stairs, elevators, escalators, or ramps with travel distance/cost, directionality (bidirectional or one-way), and wheelchair accessibility flags.
- **Graph Pathfinding**: Plan optimal routes using **A\*** or **Dijkstra**, compute **up to 3 shortest alternative routes** (Yen's algorithm), enforce **step-free / accessible-only** filtering, and handle disconnected or isolated locations gracefully.
- **Step-by-Step Building Directions**: Generates clear human-readable instructions including connection types, floor transitions, and relative turn hints (when coordinates are provided).
- **Route Deviation & Automatic Recalculation**: Detects when a newly localized position deviates from the active route and automatically recalculates a path to the destination.
- **JSON Map Import / Export**: Export environment maps to JSON and import maps into new environments.

### 2. Image-Based Visual Localization
- **Multi-Angle Reference Registration**: Attach multiple reference photos with viewing angle labels (e.g., `Front`, `Entrance`, `North Corridor`) to any registered location.
- **ORB Feature Matching & Geometric Verification**: Extracts ORB keypoints and descriptors with optional CLAHE lighting normalization, matches via BFMatcher + Lowe's ratio test, and verifies geometry with RANSAC homography inliers.
- **Image Quality Diagnostics**: Evaluates blur (Laplacian variance), brightness, and contrast, issuing clear warnings on blurry, dark, overexposed, or low-contrast inputs.
- **Strict Unknown-Location Rejection**: Rejects localization (`Unknown / Insufficient Confidence`) when good matches, confidence score, or separation over competing locations fall below configurable thresholds.
- **Visual Match Preview**: Renders side-by-side matched keypoints between the query frame and the best matching reference image.

### 3. Local Camera & Obstacle Avoidance (Preserved & Integrated)
- **Flexible Inputs**: Upload image, browser camera photo (`st.camera_input`), prerecorded video frame selector, local OpenCV webcam snapshot, and optional continuous browser WebRTC streaming.
- **Object Detection**: Cached Ultralytics YOLO (`yolo11n.pt` / `yolov8n.pt`) with adjustable confidence and COCO class filtering.
- **Optional Perception Models**: SegFormer B0 ADE20K semantic segmentation and Depth Anything V2 Small relative proximity estimation (relative proximity only, never calibrated metric distances).
- **Free-Space & Local Grid Planning**: Builds a 0-free / 1-blocked occupancy grid (using semantic walkable classes or a clearly labeled central-corridor heuristic fallback) and plans local collision-free paths with A\* or Dijkstra without diagonal corner-cutting.
- **Clear Architectural Separation**: Local camera-plane obstacle warnings are explicitly separated from building-wide graph connectivity.

---

## Architecture

```text
ComputerVisionNavigation/
├── app.py                        # Streamlit entrypoint, sidebar controls, and page routing
├── config.py                     # Shared constants, building/location types, and AppConfig
├── requirements.txt              # Core runtime dependencies
├── requirements-vision.txt       # Optional YOLO, PyTorch, SegFormer, Depth Anything V2
├── requirements-live.txt         # Optional streamlit-webrtc live browser streaming
├── modules/
│   ├── storage.py                # SQLite persistence, image/descriptor cache, JSON import/export
│   ├── localization.py           # Modular BaseVisualLocalizer + ORBVisualLocalizer & quality checks
│   ├── indoor_map.py             # Weighted IndoorMap graph, A*, Dijkstra, Yen's alternatives, rerouting
│   ├── pipeline.py               # Local frame analysis orchestrator and runtime capability checks
│   ├── ui_pages.py               # Streamlit page renderers (Dashboard, Navigation, Lab, Admin, Analytics, Settings)
│   ├── camera.py                 # Image decoding, video sampling, OpenCV webcam, optional WebRTC
│   ├── detection.py              # Ultralytics YOLO inference and record filtering
│   ├── segmentation.py           # SegFormer semantic segmentation
│   ├── depth_estimation.py       # Depth Anything V2 relative proximity estimation
│   ├── free_space.py             # Walkable/obstacle mask fusion and occupancy grid builder
│   ├── pathfinding.py            # Grid-based A* and Dijkstra with corner-cutting prevention
│   ├── navigation.py             # Local relative steering instructions and obstacle safety summary
│   └── visualization.py          # Detection, depth, free-space, ORB match, and 2D indoor map figures
├── data/                         # Created at runtime: navigation.db, reference images, ORB feature cache
└── tests/
    ├── test_detection.py
    ├── test_free_space.py
    ├── test_indoor_map.py
    ├── test_localization.py
    ├── test_navigation.py
    ├── test_pathfinding.py
    └── test_storage_and_integration.py
```

---

## Technologies Used

- **UI & Visualization**: Streamlit, Matplotlib, Pillow, Pandas
- **Computer Vision & Localization**: OpenCV (`cv2` ORB, BFMatcher, RANSAC Homography, CLAHE), NumPy
- **Optional Deep Vision**: Ultralytics YOLO, PyTorch, Hugging Face Transformers (SegFormer B0, Depth Anything V2 Small)
- **Live Streaming (Optional)**: `streamlit-webrtc`, `av`
- **Persistence & Routing**: SQLite (`sqlite3`), JSON, Python `heapq` (Dijkstra, A\*, Yen's K-shortest paths)

---

## Installation Instructions

Requires **Python 3.11+**. From a PowerShell terminal in the repository root:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Optional Pretrained Vision Models (YOLO, SegFormer, Depth Anything V2)

```powershell
pip install -r requirements-vision.txt
```

Model weights download automatically on first use. The application starts and runs indoor mapping, ORB localization, heuristic free-space analysis, and graph navigation even without these optional packages.

### Optional Live Browser Webcam Streaming

```powershell
pip install -r requirements-live.txt
```

---

## How to Run the Application

```powershell
.\.venv\Scripts\Activate.ps1
streamlit run app.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

---

## User Guide

### 1. Register an Indoor Environment
1. Open **Environment & Map Manager** from the sidebar.
2. Under **Environments & Import/Export**, enter an **Environment Name** (e.g., *City General Hospital*, *Terminal 2*), select a **Building Type**, and click **Create Environment**.
3. Ensure the environment is selected under **Active Environment** in the sidebar.

### 2. Add Locations and Reference Images
1. Switch to the **Locations & Reference Images** tab.
2. Fill in **Location Name**, **Floor / Level**, **Category**, optional `(x, y)` coordinates, and click **Register Location**.
3. Select the location on the right, enter a **Viewing angle / label** (e.g., `Front View`, `Hallway Entrance`), and upload one or more images (or capture via camera/webcam).
4. Review the automatic quality score and ORB keypoint count shown for each saved reference image.

### 3. Connect Locations
1. Switch to the **Connections & Map Preview** tab.
2. Select **From** and **To** locations, set **Distance / Cost**, **Connection Type** (`corridor`, `door`, `junction`, `stairs`, `elevator`, etc.), **Bidirectional**, and **Wheelchair Accessible** flags, then click **Save Connection**.
3. Inspect the **Indoor Map Graph** preview and check for any isolated or disconnected locations.

### 4. Navigate Between Locations
1. Open **Navigate Indoor Map**.
2. Choose **Visual Localization (Camera / Image)** and upload/capture a frame (or choose **Manual Starting Location**).
3. Select your **Destination**, map routing algorithm (**A\*** or **Dijkstra**), and optional **Accessible / step-free only** filter.
4. Click **Localize, Route & Check Obstacles** to view:
   - Identified location, confidence score, quality metrics, and ORB keypoint match visualization.
   - 2D indoor map with primary and alternative routes plus step-by-step building directions.
   - Automatic deviation detection and route recalculation when you localize at a new off-route location.
   - Local camera-frame obstacle warnings and free-space analysis.

---

## Running Tests

Run the full unit and integration test suite using Python's standard `unittest`:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The test suite verifies:
- SQLite persistence across restarts, JSON import/export, and corrupted DB / missing cache recovery
- ORB visual localization, multi-angle support, blur/dark/blank quality rejection, and unknown-location rejection
- Indoor map graph validation, A\* and Dijkstra optimality, accessibility filtering, alternative routes, disconnected graphs, directions, and deviation recalculation
- YOLO detection record filtering, occupancy grid generation, grid pathfinding (A\* & Dijkstra), and local navigation instructions

---

## Known Limitations

- **Visual Feature Sensitivity**: ORB relies on textured visual corners/landmarks; plain blank walls, severe motion blur, extreme darkness, or visually identical corridors may fail to localize or trigger ambiguous-match rejection.
- **No Metric Scale from Monocular Camera**: Relative depth estimates and image-plane free-space grids are not calibrated in metres and do not replace certified safety sensors or LiDAR/SLAM hardware.
- **Optional Deep Models**: YOLO, SegFormer, and Depth Anything V2 require installing `requirements-vision.txt` and downloading weights on first use; without them, local obstacle detection is gracefully skipped and free space uses the labeled central-corridor heuristic.
- **Static Reference Database**: Significant physical renovations, lighting changes, or relocated signage may require adding updated reference images for affected locations.

---

## Future Improvements

- Plug-in deep image-embedding localization backend (e.g., CLIP / DINOv2 / NetVLAD) alongside ORB via the `BaseVisualLocalizer` interface for stronger invariance to lighting and viewpoint changes.
- Multi-floor SVG/CAD floorplan overlay image alignment for visual coordinate picking.
- Continuous sequential localization tracking over live WebRTC video streams with temporal smoothing.
- Voice-guided turn-by-turn audio cues and mobile-first responsive layout.
