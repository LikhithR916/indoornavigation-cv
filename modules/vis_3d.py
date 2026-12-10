"""3D game-style Three.js indoor map renderer (point cloud, extruded walls, billboards, route, avatar)."""

from __future__ import annotations

from functools import lru_cache
import json
from typing import Any

import numpy as np

from config import BASE_DIR, CONFIG
from modules.indoor_map import IndoorMap
from modules.slam.base import MapResult

_JS_DIR = BASE_DIR / "assets" / "js"


@lru_cache(maxsize=1)
def _load_three_bundle() -> tuple[str, str]:
    three_js = (_JS_DIR / "three.min.js").read_text(encoding="utf-8")
    orbit_js = (_JS_DIR / "OrbitControls.js").read_text(encoding="utf-8")
    return three_js, orbit_js


def _downsample_point_cloud(
    xyz: np.ndarray,
    rgb: np.ndarray,
    max_points: int = CONFIG.max_point_cloud_vis_points,
) -> tuple[list[list[float]], list[list[float]]]:
    n = len(xyz)
    if n == 0:
        return [], []
    if n > max_points:
        step = max(1, n // max_points)
        idx = np.arange(0, n, step)[:max_points]
        xyz = xyz[idx]
        rgb = rgb[idx]
    pts = np.round(xyz, 3).tolist()
    cols = np.round(np.asarray(rgb, dtype=np.float32) / 255.0, 3).tolist()
    return pts, cols


def _extract_wall_boxes(occupancy_grid: dict[str, Any] | None, max_boxes: int = 3500) -> list[list[float]]:
    """Convert occupied wall cells near free corridors into [wx, wy, size] boxes for instanced rendering."""
    if occupancy_grid is None or occupancy_grid.get("grid") is None:
        return []
    grid = np.asarray(occupancy_grid["grid"], dtype=np.uint8)
    rows, cols = grid.shape
    ox, oy = occupancy_grid["origin_xy"]
    res = float(occupancy_grid["resolution_m"])

    # Only extrude boundary walls adjacent to at least one free cell (cleaner & faster!)
    free = grid == 0
    adj_free = np.zeros_like(free)
    adj_free[1:, :] |= free[:-1, :]
    adj_free[:-1, :] |= free[1:, :]
    adj_free[:, 1:] |= free[:, :-1]
    adj_free[:, :-1] |= free[:, 1:]
    wall_mask = (grid == 1) & adj_free
    ys, xs = np.where(wall_mask)
    if len(xs) == 0:
        return []
    if len(xs) > max_boxes:
        stride = max(1, len(xs) // max_boxes)
        xs = xs[::stride][:max_boxes]
        ys = ys[::stride][:max_boxes]

    boxes = []
    for r, c in zip(ys, xs):
        wx = float(ox) + (float(c) + 0.5) * res
        wy = float(oy) + (float(r) + 0.5) * res
        boxes.append([round(wx, 3), round(wy, 3), round(res, 3)])
    return boxes


def render_3d_map_html(
    indoor_map: IndoorMap,
    map_result: MapResult | None = None,
    primary_route: list[str] | None = None,
    user_pos_xy: tuple[float, float] | None = None,
    user_heading_deg: float | None = None,
    floor_filter: str | None = None,
    max_points: int = CONFIG.max_point_cloud_vis_points,
    height_px: int = 580,
) -> str:
    """Render an interactive Three.js 3D walkthrough scene embedded safely in HTML."""
    three_js, orbit_js = _load_three_bundle()

    pts: list[list[float]] = []
    cols: list[list[float]] = []
    wall_boxes: list[list[float]] = []
    if map_result is not None:
        pts, cols = _downsample_point_cloud(
            map_result.point_cloud.xyz, map_result.point_cloud.rgb, max_points=max_points
        )
        wall_boxes = _extract_wall_boxes(map_result.occupancy_grid)

    nodes = []
    node_pos_map: dict[str, list[float]] = {}
    for lid, loc in indoor_map.locations.items():
        if floor_filter and floor_filter != "All" and loc.get("floor") != floor_filter:
            continue
        if loc.get("x") is None or loc.get("y") is None:
            continue
        x, y, z = float(loc["x"]), float(loc["y"]), float(loc.get("z") or 0.0)
        node_pos_map[lid] = [x, y, z]
        nodes.append(
            {
                "id": lid,
                "name": loc["name"],
                "category": loc.get("category", "Room"),
                "x": round(x, 3),
                "y": round(y, 3),
                "z": round(z, 3),
            }
        )

    route_pts: list[list[float]] = []
    for lid in primary_route or []:
        if lid in node_pos_map:
            route_pts.append(node_pos_map[lid])

    scene_data = {
        "points": pts,
        "colors": cols,
        "walls": wall_boxes,
        "nodes": nodes,
        "route": route_pts,
        "user_pos": [round(float(user_pos_xy[0]), 3), round(float(user_pos_xy[1]), 3)] if user_pos_xy else None,
        "user_heading": float(user_heading_deg or 0.0),
        "wall_height": 2.4 if indoor_map.is_scale_calibrated else 1.2,
    }
    scene_json = json.dumps(scene_data)

    return f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body {{ margin: 0; padding: 0; background: #f1f5f9; color: #0f294a; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; overflow: hidden; }}
  #container {{ position: relative; width: 100%; height: {height_px}px; border: 1px solid #bfdbfe; border-radius: 12px; overflow: hidden; box-shadow: 0 4px 14px rgba(15, 41, 74, 0.06); }}
  #hud {{ position: absolute; top: 10px; left: 10px; z-index: 10; display: flex; gap: 6px; flex-wrap: wrap; }}
  .btn {{ background: rgba(255, 255, 255, 0.94); color: #0f294a; border: 1px solid #bfdbfe; border-radius: 8px; padding: 6px 10px; font-size: 12px; font-weight: 600; cursor: pointer; box-shadow: 0 2px 6px rgba(15,41,74,0.08); }}
  .btn.active {{ border-color: #1d4ed8; color: #ffffff; background: #1d4ed8; }}
  #stats {{ position: absolute; bottom: 10px; right: 12px; z-index: 10; background: rgba(255, 255, 255, 0.94); border: 1px solid #bfdbfe; border-radius: 8px; padding: 5px 10px; font-size: 11px; color: #1d4ed8; font-weight: 600; }}
  #help {{ position: absolute; bottom: 10px; left: 10px; z-index: 10; max-width: 62%; background: rgba(255, 255, 255, 0.92); border: 1px solid #bfdbfe; border-radius: 8px; padding: 5px 10px; font-size: 11px; color: #334155; }}
</style>
</head>
<body>
<div id="container">
  <div id="hud">
    <button class="btn active" id="btnOrbit">Orbit Camera</button>
    <button class="btn" id="btnFollow">Follow User</button>
    <button class="btn active" id="btnWalls">Walls</button>
    <button class="btn active" id="btnPts">Point Cloud</button>
    <button class="btn active" id="btnLabels">Room Labels</button>
  </div>
  <div id="stats">FPS: -- · Pts: {len(pts)} · Walls: {len(wall_boxes)}</div>
  <div id="help">Drag: Orbit · Right-drag: Pan · Scroll: Zoom · Cyan tube: A* shortest route</div>
</div>
<script>{three_js}</script>
<script>{orbit_js}</script>
<script>
const S = {scene_json};
const container = document.getElementById('container');
const scene = new THREE.Scene();
scene.background = new THREE.Color(0xeff6ff);
scene.fog = new THREE.FogExp2(0xeff6ff, 0.009);

const camera = new THREE.PerspectiveCamera(58, container.clientWidth / {height_px}, 0.05, 400);
const renderer = new THREE.WebGLRenderer({{ antialias: true, powerPreference: 'high-performance' }});
renderer.setSize(container.clientWidth, {height_px});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
container.appendChild(renderer.domElement);

const controls = new THREE.OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;

// Coordinate helper: map (x, y, z_up) -> Three.js (x, z_up, -y)
function m2t(x, y, z) {{ return new THREE.Vector3(x, z || 0, -y); }}

// Compute scene center & span
let minX=1e9, maxX=-1e9, minY=1e9, maxY=-1e9;
for (const n of S.nodes) {{ minX=Math.min(minX,n.x); maxX=Math.max(maxX,n.x); minY=Math.min(minY,n.y); maxY=Math.max(maxY,n.y); }}
for (const p of S.points) {{ minX=Math.min(minX,p[0]); maxX=Math.max(maxX,p[0]); minY=Math.min(minY,p[1]); maxY=Math.max(maxY,p[1]); }}
if (minX > maxX) {{ minX=-6; maxX=6; minY=-6; maxY=6; }}
const cx = (minX+maxX)*0.5, cy = (minY+maxY)*0.5;
const span = Math.max(maxX-minX, maxY-minY, 8);
const centerT = m2t(cx, cy, 0);

// Lighting
scene.add(new THREE.AmbientLight(0x94a3b8, 0.9));
const dirLight = new THREE.DirectionalLight(0xe0f2fe, 0.85);
dirLight.position.set(centerT.x + 15, 28, centerT.z + 18);
scene.add(dirLight);

// Floor plane + grid
const floorGeo = new THREE.PlaneGeometry(span * 2.2, span * 2.2);
const floorMat = new THREE.MeshStandardMaterial({{ color: 0xffffff, roughness: 0.9, metalness: 0.05 }});
const floorMesh = new THREE.Mesh(floorGeo, floorMat);
floorMesh.rotation.x = -Math.PI / 2;
floorMesh.position.set(centerT.x, -0.01, centerT.z);
scene.add(floorMesh);

const gridHelper = new THREE.GridHelper(Math.ceil(span * 2), Math.min(80, Math.max(16, Math.ceil(span * 2))), 0x93c5fd, 0xdbeafe);
gridHelper.position.set(centerT.x, 0.0, centerT.z);
scene.add(gridHelper);

// Sparse Point Cloud
let pointsObj = null;
if (S.points.length > 0) {{
  const pGeo = new THREE.BufferGeometry();
  const posArr = new Float32Array(S.points.length * 3);
  const colArr = new Float32Array(S.points.length * 3);
  for (let i = 0; i < S.points.length; i++) {{
    const p = S.points[i];
    const c = S.colors[i] || [0.5, 0.7, 0.9];
    posArr[i*3] = p[0]; posArr[i*3+1] = Math.max(0, p[2]); posArr[i*3+2] = -p[1];
    colArr[i*3] = c[0]; colArr[i*3+1] = c[1]; colArr[i*3+2] = c[2];
  }}
  pGeo.setAttribute('position', new THREE.BufferAttribute(posArr, 3));
  pGeo.setAttribute('color', new THREE.BufferAttribute(colArr, 3));
  const pMat = new THREE.PointsMaterial({{ size: 0.08, vertexColors: true, transparent: true, opacity: 0.85 }});
  pointsObj = new THREE.Points(pGeo, pMat);
  scene.add(pointsObj);
}}

// Extruded Walls from Occupancy Grid (single InstancedMesh draw call)
let wallsMesh = null;
if (S.walls.length > 0) {{
  const wallH = S.wall_height;
  const wGeo = new THREE.BoxGeometry(1, wallH, 1);
  const wMat = new THREE.MeshStandardMaterial({{ color: 0x334155, roughness: 0.65, metalness: 0.15, transparent: true, opacity: 0.78 }});
  wallsMesh = new THREE.InstancedMesh(wGeo, wMat, S.walls.length);
  const dummy = new THREE.Object3D();
  S.walls.forEach((b, idx) => {{
    dummy.position.set(b[0], wallH * 0.5, -b[1]);
    dummy.scale.set(b[2] * 0.96, 1.0, b[2] * 0.96);
    dummy.updateMatrix();
    wallsMesh.setMatrixAt(idx, dummy.matrix);
  }});
  wallsMesh.instanceMatrix.needsUpdate = true;
  scene.add(wallsMesh);
}}

// Room Billboard Sprites
const labelsGroup = new THREE.Group();
function makeLabelSprite(text, bgColor) {{
  const cv = document.createElement('canvas');
  cv.width = 256; cv.height = 64;
  const ctx = cv.getContext('2d');
  ctx.fillStyle = bgColor || 'rgba(15, 23, 42, 0.88)';
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 3;
  ctx.beginPath();
  ctx.roundRect(4, 6, 248, 52, 12);
  ctx.fill(); ctx.stroke();
  ctx.fillStyle = '#f8fafc';
  ctx.font = 'bold 24px system-ui, sans-serif';
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillText(text.slice(0, 18), 128, 33);
  const tex = new THREE.CanvasTexture(cv);
  const mat = new THREE.SpriteMaterial({{ map: tex, transparent: true, depthTest: false }});
  const sp = new THREE.Sprite(mat);
  sp.scale.set(2.2, 0.55, 1);
  return sp;
}}

S.nodes.forEach(n => {{
  const nodeGeo = new THREE.CylinderGeometry(0.18, 0.18, 0.12, 16);
  const nodeMat = new THREE.MeshStandardMaterial({{ color: 0x0284c7, emissive: 0x0369a1, emissiveIntensity: 0.5 }});
  const marker = new THREE.Mesh(nodeGeo, nodeMat);
  marker.position.copy(m2t(n.x, n.y, 0.06));
  scene.add(marker);

  const sp = makeLabelSprite(n.name);
  sp.position.copy(m2t(n.x, n.y, S.wall_height * 0.85));
  labelsGroup.add(sp);
}});
scene.add(labelsGroup);

// Glowing A* Route Path
let beaconMesh = null;
if (S.route.length >= 2) {{
  const curvePts = S.route.map(p => m2t(p[0], p[1], 0.22));
  const curve = new THREE.CatmullRomCurve3(curvePts, false, 'catmullrom', 0.12);
  const tubeGeo = new THREE.TubeGeometry(curve, Math.max(24, S.route.length * 12), 0.11, 10, false);
  const tubeMat = new THREE.MeshStandardMaterial({{
    color: 0x38bdf8,
    emissive: 0x0ea5e9,
    emissiveIntensity: 1.4,
    roughness: 0.2,
  }});
  scene.add(new THREE.Mesh(tubeGeo, tubeMat));

  // Destination beacon
  const last = S.route[S.route.length - 1];
  const bGeo = new THREE.TorusGeometry(0.45, 0.06, 12, 32);
  const bMat = new THREE.MeshBasicMaterial({{ color: 0xf43f5e }});
  beaconMesh = new THREE.Mesh(bGeo, bMat);
  beaconMesh.rotation.x = Math.PI / 2;
  beaconMesh.position.copy(m2t(last[0], last[1], 0.15));
  scene.add(beaconMesh);
}}

// User Avatar Arrow
let userGroup = null;
let userPosVec = null;
if (S.user_pos) {{
  userGroup = new THREE.Group();
  const coneGeo = new THREE.ConeGeometry(0.28, 0.72, 16);
  coneGeo.rotateX(Math.PI / 2);
  const coneMat = new THREE.MeshStandardMaterial({{ color: 0x22c55e, emissive: 0x16a34a, emissiveIntensity: 0.8 }});
  const arrow = new THREE.Mesh(coneGeo, coneMat);
  userGroup.add(arrow);
  const haloGeo = new THREE.RingGeometry(0.36, 0.46, 24);
  haloGeo.rotateX(-Math.PI / 2);
  const haloMat = new THREE.MeshBasicMaterial({{ color: 0x4ade80, side: THREE.DoubleSide }});
  const halo = new THREE.Mesh(haloGeo, haloMat);
  halo.position.y = -0.25;
  userGroup.add(halo);
  userPosVec = m2t(S.user_pos[0], S.user_pos[1], 0.35);
  userGroup.position.copy(userPosVec);
  // heading_deg is in map XY plane (0 = +X, 90 = +Y -> -Z_three)
  const rad = (S.user_heading * Math.PI) / 180.0;
  userGroup.rotation.y = rad + Math.PI / 2;
  scene.add(userGroup);
}}

camera.position.set(centerT.x, Math.max(8, span * 0.75), centerT.z + Math.max(8, span * 0.75));
controls.target.copy(centerT);
controls.update();

let followMode = false;
function setFollow(enabled) {{
  followMode = enabled && !!userPosVec;
  document.getElementById('btnFollow').classList.toggle('active', followMode);
  document.getElementById('btnOrbit').classList.toggle('active', !followMode);
  if (followMode && userPosVec) {{
    const rad = (S.user_heading * Math.PI) / 180.0;
    const dx = Math.cos(rad), dz = -Math.sin(rad);
    camera.position.set(userPosVec.x - dx * 4.5, 2.8, userPosVec.z - dz * 4.5);
    controls.target.set(userPosVec.x + dx * 2.0, 0.6, userPosVec.z + dz * 2.0);
    controls.update();
  }}
}}

document.getElementById('btnOrbit').onclick = () => setFollow(false);
document.getElementById('btnFollow').onclick = () => setFollow(true);
document.getElementById('btnWalls').onclick = (e) => {{
  if (wallsMesh) wallsMesh.visible = !wallsMesh.visible;
  e.target.classList.toggle('active');
}};
document.getElementById('btnPts').onclick = (e) => {{
  if (pointsObj) pointsObj.visible = !pointsObj.visible;
  e.target.classList.toggle('active');
}};
document.getElementById('btnLabels').onclick = (e) => {{
  labelsGroup.visible = !labelsGroup.visible;
  e.target.classList.toggle('active');
}};

window.addEventListener('resize', () => {{
  const w = container.clientWidth || 720;
  camera.aspect = w / {height_px};
  camera.updateProjectionMatrix();
  renderer.setSize(w, {height_px});
}});

let frames = 0, lastTs = performance.now();
const statsEl = document.getElementById('stats');
function animate(now) {{
  requestAnimationFrame(animate);
  frames++;
  if (now - lastTs >= 500) {{
    const fps = Math.round((frames * 1000) / (now - lastTs));
    statsEl.textContent = `FPS: ${{fps}} · Pts: {len(pts)} · Walls: {len(wall_boxes)}`;
    frames = 0; lastTs = now;
  }}
  if (beaconMesh) {{
    const sc = 1.0 + 0.2 * Math.sin(now * 0.005);
    beaconMesh.scale.set(sc, sc, 1);
  }}
  controls.update();
  renderer.render(scene, camera);
}}
requestAnimationFrame(animate);
</script>
</body>
</html>
"""
