# AI-Powered Computer Vision Navigation

A modular Python/Streamlit academic prototype that analyzes an image or video frame, detects common obstacles, estimates candidate free space, builds a coarse occupancy grid, and plans a route with A* or Dijkstra.

## Features

- Image upload, camera photo, pre-recorded video frame selection, local webcam snapshots, and optional continuous browser webcam streaming.
- Cached Ultralytics YOLO detection with adjustable confidence, COCO-class filters, labels, boxes, and class counts.
- Optional SegFormer ADE20K semantic segmentation for road, sidewalk, floor, and path regions.
- Optional Depth Anything V2 Small monocular depth estimation. Results are relative proximity estimates, never metres.
- Conservative free-space estimation and a 0-free / 1-blocked occupancy grid. If segmentation is unavailable, the app labels and uses a central-corridor heuristic; unknown regions remain blocked.
- A* and Dijkstra pathfinding, diagonal corner-cutting prevention, destination selection, path overlays, and short turn instructions.
- Per-frame analytics for counts, path length, blocked cells, processing rate, and A* / Dijkstra comparison.
- CPU fallback with automatic CUDA selection where PyTorch and CUDA are available.
- Optional Streamlit-WebRTC live object detection.

## Project structure

```text
ComputerVisionNavigation/
├── app.py
├── config.py
├── requirements.txt
├── requirements-vision.txt
├── requirements-live.txt
├── README.md
├── modules/
│   ├── camera.py
│   ├── detection.py
│   ├── segmentation.py
│   ├── depth_estimation.py
│   ├── free_space.py
│   ├── pathfinding.py
│   ├── navigation.py
│   └── visualization.py
├── models/
├── assets/
└── tests/
    ├── test_detection.py
    ├── test_free_space.py
    ├── test_pathfinding.py
    └── test_navigation.py
```

## Install on Windows

Use Python 3.11 or newer. From a PowerShell terminal in this folder:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Start the dashboard:

```powershell
streamlit run app.py
```

### Optional pretrained models

To enable YOLO, segmentation, and monocular depth, install:

```powershell
pip install -r requirements-vision.txt
```

The first use downloads model weights to the normal Ultralytics / Hugging Face cache. The app caches loaded models in memory and will continue to launch if these optional packages or weights are missing. Enable segmentation and depth individually in the sidebar.

For live browser-camera streaming, install:

```powershell
pip install -r requirements-live.txt
```

Then select **Analyze frame → Live webcam** and allow browser camera access. Use **Webcam snapshot** and choose a device index if continuous streaming is unavailable. Local video camera access depends on operating-system permissions; on remote deployments, WebRTC also requires HTTPS and suitable STUN/TURN connectivity.

## How to use

1. Open **Analyze frame**.
2. Choose **Upload image**, **Take a photo**, **Video file**, **Webcam snapshot**, or **Live webcam**. With a video, select the frame to analyze.
3. Adjust confidence, classes, optional models, grid resolution, and planner in the sidebar.
4. Select a target row and column. The default target is at the far edge; the start is near the camera at the lower center.
5. Select **Analyze selected frame**. Review detection, segmentation/depth, free-space, and path-overlay tabs.
6. Use **Navigation** for the path and instructions; use **Analytics** to compare A* and Dijkstra.
7. For a moving scene, choose another video timestamp and analyze that frame again. The free-space grid and route are recalculated from the new detections.

## Architecture and algorithms

- **Detection:** Small pretrained YOLO model, confidence filtering, and reusable detection records.
- **Segmentation:** SegFormer B0 trained on ADE20K supplies semantic pixel classes. Road-like labels are treated as candidate walkable surface.
- **Depth:** Depth Anything V2 Small estimates relative depth. The colored map ranks pixels by relative proximity; it is not calibrated to physical distance.
- **Free space:** When semantic output is available, only detected road/sidewalk/floor/path pixels are candidates. Detected objects are expanded into safety buffers. Otherwise a clearly labeled central-corridor heuristic is used, and all unknown pixels stay blocked.
- **Occupancy grid:** Each cell is free (0) only when enough of that cell is candidate walkable area and its blocked-pixel ratio is low; otherwise it is blocked (1).
- **Pathfinding:** A* uses Euclidean/octile-style cost estimates for 8-way movement, or Manhattan cost for 4-way movement. Diagonal moves cannot cut between two blocked cardinal neighbors. Dijkstra is included as a comparison.
- **Navigation:** Grid-path heading changes are converted into relative forward/left/right instructions. They refer to the selected camera view, not compass directions.
- **Caching:** Model loaders are cached. Video frames are sampled and cached; the app does not re-run inference on every Streamlit rerun.

## Data and model sources

- YOLO uses pretrained COCO weights from Ultralytics; its class list is selectable.
- Segmentation uses the NVIDIA SegFormer B0 ADE20K checkpoint: https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512
- Relative depth uses Depth Anything V2 Small: https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf
- No dataset training or paid API is required.

## Tests

Run the algorithm and output-format tests with the standard library:

```powershell
python -m unittest discover -s tests -v
```

The test suite covers detection record filtering, occupancy-grid convention, nearest free cell, A*, Dijkstra, no-path handling, diagonal corner-cutting prevention, and navigation instruction generation.

## Limitations

This is an academic prototype, not a validated safety system. A single RGB camera cannot guarantee free space or metric depth. Semantic predictions can be wrong; the fallback corridor is only a conservative visual heuristic. Object boxes may not correspond to the ground footprint. Paths are in image-grid cells, not metres, and camera motion may invalidate an image-plane route. Re-analyze later video frames to update obstacle occupancy. Validate outputs in a controlled environment before any real-world navigation use.

