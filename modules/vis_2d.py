"""Interactive 2D top-down map viewer (occupancy grid, trajectory, route, heading arrow, zoom/pan)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from modules.indoor_map import IndoorMap


def render_2d_map_html(
    indoor_map: IndoorMap,
    occupancy_grid: dict[str, Any] | None = None,
    trajectory_xy: list[list[float]] | None = None,
    primary_route: list[str] | None = None,
    alternative_routes: list[list[str]] | None = None,
    user_pos_xy: tuple[float, float] | None = None,
    user_heading_deg: float | None = None,
    floor_filter: str | None = None,
    height_px: int = 520,
) -> str:
    """Build a self-contained HTML5 Canvas 2D map with pan, zoom, occupancy grid, and heading arrow."""
    nodes = []
    for lid, loc in indoor_map.locations.items():
        if floor_filter and floor_filter != "All" and loc.get("floor") != floor_filter:
            continue
        if loc.get("x") is None or loc.get("y") is None:
            continue
        nodes.append(
            {
                "id": lid,
                "name": loc["name"],
                "floor": loc.get("floor", "Ground"),
                "category": loc.get("category", "Room"),
                "x": float(loc["x"]),
                "y": float(loc["y"]),
                "confirmed": bool(loc.get("confirmed", True)),
                "source": loc.get("node_source", "manual"),
            }
        )

    visible_ids = {n["id"] for n in nodes}
    edges = []
    seen = set()
    for (u, v), detail in indoor_map.edge_details.items():
        if u not in visible_ids or v not in visible_ids:
            continue
        bidir = bool(detail.get("bidirectional", True))
        key = (min(u, v), max(u, v)) if bidir else (u, v)
        if key in seen:
            continue
        seen.add(key)
        edges.append(
            {
                "u": u,
                "v": v,
                "distance": float(detail["distance"]),
                "type": detail.get("connection_type", "corridor"),
                "accessible": bool(detail.get("accessible", True)),
                "disabled": bool(detail.get("disabled", False)),
            }
        )

    occ_payload = None
    if occupancy_grid is not None and occupancy_grid.get("grid") is not None:
        grid_arr = np.asarray(occupancy_grid["grid"], dtype=np.uint8)
        occ_payload = {
            "rows": int(grid_arr.shape[0]),
            "cols": int(grid_arr.shape[1]),
            "origin": [float(occupancy_grid["origin_xy"][0]), float(occupancy_grid["origin_xy"][1])],
            "res": float(occupancy_grid["resolution_m"]),
            "data": grid_arr.flatten().tolist(),
        }

    payload = {
        "nodes": nodes,
        "edges": edges,
        "trajectory": trajectory_xy or [],
        "primary_route": primary_route or [],
        "alt_routes": alternative_routes or [],
        "user_pos": list(user_pos_xy) if user_pos_xy is not None else None,
        "user_heading": float(user_heading_deg) if user_heading_deg is not None else None,
        "occupancy": occ_payload,
        "unit": "m (calibrated)" if indoor_map.is_scale_calibrated else "rel. units (uncalibrated)",
    }

    data_json = json.dumps(payload)
    return f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body {{ margin: 0; padding: 0; background: #ffffff; color: #0f294a; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; overflow: hidden; }}
  #wrap {{ position: relative; width: 100%; height: {height_px}px; border: 1px solid #bfdbfe; border-radius: 12px; overflow: hidden; background: #ffffff; box-shadow: 0 4px 14px rgba(15, 41, 74, 0.06); }}
  canvas {{ display: block; width: 100%; height: 100%; cursor: grab; touch-action: none; }}
  canvas:active {{ cursor: grabbing; }}
  .hud {{ position: absolute; top: 10px; left: 10px; display: flex; gap: 6px; z-index: 10; flex-wrap: wrap; }}
  .btn {{ background: rgba(255, 255, 255, 0.95); color: #0f294a; border: 1px solid #bfdbfe; border-radius: 8px; padding: 6px 11px; font-size: 12px; font-weight: 600; cursor: pointer; box-shadow: 0 2px 6px rgba(15,41,74,0.08); }}
  .btn:hover {{ border-color: #1d4ed8; color: #1d4ed8; background: #eff6ff; }}
  .badge {{ position: absolute; bottom: 10px; left: 10px; background: rgba(255, 255, 255, 0.94); border: 1px solid #bfdbfe; border-radius: 8px; padding: 5px 10px; font-size: 11px; color: #1e3a8a; font-weight: 500; }}
</style>
</head>
<body>
<div id="wrap">
  <div class="hud">
    <button class="btn" id="zIn">+ Zoom In</button>
    <button class="btn" id="zOut">- Zoom Out</button>
    <button class="btn" id="zReset">Reset View</button>
  </div>
  <canvas id="c"></canvas>
  <div class="badge" id="info">Drag to pan · Scroll to zoom · Scale: {payload["unit"]}</div>
</div>
<script>
const D = {data_json};
const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d');
let W = 800, H = {height_px};
function resize() {{
  const r = canvas.parentElement.getBoundingClientRect();
  W = canvas.width = Math.max(300, Math.floor(r.width * window.devicePixelRatio));
  H = canvas.height = Math.max(240, Math.floor(r.height * window.devicePixelRatio));
  ctx.setTransform(1,0,0,1,0,0);
  draw();
}}
window.addEventListener('resize', resize);

// Compute world bounds
let minX = 1e9, maxX = -1e9, minY = 1e9, maxY = -1e9;
for (const n of D.nodes) {{ minX = Math.min(minX, n.x); maxX = Math.max(maxX, n.x); minY = Math.min(minY, n.y); maxY = Math.max(maxY, n.y); }}
for (const p of D.trajectory) {{ minX = Math.min(minX, p[0]); maxX = Math.max(maxX, p[0]); minY = Math.min(minY, p[1]); maxY = Math.max(maxY, p[1]); }}
if (D.occupancy) {{
  const o = D.occupancy;
  minX = Math.min(minX, o.origin[0]); maxX = Math.max(maxX, o.origin[0] + o.cols * o.res);
  minY = Math.min(minY, o.origin[1]); maxY = Math.max(maxY, o.origin[1] + o.rows * o.res);
}}
if (minX > maxX) {{ minX = -5; maxX = 5; minY = -5; maxY = 5; }}
const cx0 = (minX + maxX) * 0.5, cy0 = (minY + maxY) * 0.5;
const span = Math.max(maxX - minX, maxY - minY, 2.0);
let cam = {{ x: cx0, y: cy0, scale: 1.0 }};
function resetCam() {{
  const padPx = Math.min(W, H) * 0.56;
  cam = {{ x: cx0, y: cy0, scale: padPx / span }};
  draw();
}}
function w2s(wx, wy) {{
  return [W * 0.5 + (wx - cam.x) * cam.scale, H * 0.5 - (wy - cam.y) * cam.scale];
}}

const nodeMap = {{}};
for (const n of D.nodes) nodeMap[n.id] = n;

function draw() {{
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, W, H);

  // Subtle architectural grid
  const step = Math.max(24, Math.min(64, cam.scale));
  ctx.strokeStyle = '#f1f5f9';
  ctx.lineWidth = 1;
  for (let gx = (W * 0.5) % step; gx < W; gx += step) {{ ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke(); }}
  for (let gy = (H * 0.5) % step; gy < H; gy += step) {{ ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke(); }}

  // Occupancy grid
  if (D.occupancy) {{
    const o = D.occupancy;
    const cellPx = o.res * cam.scale;
    for (let r = 0; r < o.rows; r++) {{
      for (let c = 0; c < o.cols; c++) {{
        const val = o.data[r * o.cols + c];
        if (val === 0) {{
          const wx = o.origin[0] + c * o.res;
          const wy = o.origin[1] + (r + 1) * o.res;
          const [sx, sy] = w2s(wx, wy);
          ctx.fillStyle = 'rgba(219, 234, 254, 0.78)';
          ctx.fillRect(sx, sy, Math.ceil(cellPx) + 0.5, Math.ceil(cellPx) + 0.5);
        }} else {{
          const wx = o.origin[0] + c * o.res;
          const wy = o.origin[1] + (r + 1) * o.res;
          const [sx, sy] = w2s(wx, wy);
          ctx.fillStyle = 'rgba(148, 163, 184, 0.35)';
          ctx.fillRect(sx, sy, Math.ceil(cellPx) + 0.5, Math.ceil(cellPx) + 0.5);
        }}
      }}
    }}
  }}

  // Walked trajectory
  if (D.trajectory.length > 1) {{
    ctx.beginPath();
    D.trajectory.forEach((pt, idx) => {{
      const [sx, sy] = w2s(pt[0], pt[1]);
      if (idx === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    }});
    ctx.strokeStyle = 'rgba(59, 130, 246, 0.40)';
    ctx.lineWidth = 2 * window.devicePixelRatio;
    ctx.stroke();
  }}

  // Base edges
  const routePairs = new Set();
  for (let i = 0; i < D.primary_route.length - 1; i++) {{
    routePairs.add(D.primary_route[i] + '|' + D.primary_route[i + 1]);
    routePairs.add(D.primary_route[i + 1] + '|' + D.primary_route[i]);
  }}
  const altPairs = new Set();
  for (const ar of D.alt_routes) {{
    for (let i = 0; i < ar.length - 1; i++) {{
      altPairs.add(ar[i] + '|' + ar[i + 1]);
      altPairs.add(ar[i + 1] + '|' + ar[i]);
    }}
  }}

  for (const e of D.edges) {{
    const a = nodeMap[e.u], b = nodeMap[e.v];
    if (!a || !b) continue;
    const [x1, y1] = w2s(a.x, a.y), [x2, y2] = w2s(b.x, b.y);
    const key = e.u + '|' + e.v;
    const isPrim = routePairs.has(key);
    const isAlt = !isPrim && altPairs.has(key);
    ctx.save();
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    if (e.disabled) {{
      ctx.strokeStyle = '#94a3b8'; ctx.setLineDash([4, 4]); ctx.lineWidth = 1.5 * window.devicePixelRatio;
    }} else if (isPrim) {{
      ctx.strokeStyle = '#1d4ed8'; ctx.lineWidth = 4.6 * window.devicePixelRatio;
    }} else if (isAlt) {{
      ctx.strokeStyle = '#f59e0b'; ctx.setLineDash([7, 5]); ctx.lineWidth = 2.4 * window.devicePixelRatio;
    }} else {{
      ctx.strokeStyle = e.accessible ? '#93c5fd' : '#8b5cf6'; ctx.lineWidth = 2.0 * window.devicePixelRatio;
    }}
    ctx.stroke();
    ctx.restore();

    // Edge distance label
    const mx = (x1 + x2) * 0.5, my = (y1 + y2) * 0.5;
    ctx.fillStyle = isPrim ? '#1e3a8a' : '#475569';
    ctx.font = `600 ${{Math.round(10 * window.devicePixelRatio)}}px sans-serif`;
    ctx.fillText(e.distance.toFixed(1), mx + 3, my - 3);
  }}

  // Nodes
  const routeSet = new Set(D.primary_route);
  const startId = D.primary_route[0] || null;
  const destId = D.primary_route.length ? D.primary_route[D.primary_route.length - 1] : null;
  for (const n of D.nodes) {{
    const [sx, sy] = w2s(n.x, n.y);
    const r = (n.id === startId || n.id === destId ? 8 : 6) * window.devicePixelRatio;
    ctx.beginPath();
    ctx.arc(sx, sy, r, 0, Math.PI * 2);
    ctx.fillStyle = n.id === startId ? '#16a34a' : (n.id === destId ? '#dc2626' : (routeSet.has(n.id) ? '#1d4ed8' : '#3b82f6'));
    ctx.fill();
    ctx.lineWidth = 2 * window.devicePixelRatio;
    ctx.strokeStyle = n.confirmed ? '#ffffff' : '#f59e0b';
    ctx.stroke();

    const tag = n.confirmed ? n.name : `${{n.name}} (auto)`;
    ctx.fillStyle = '#0f294a';
    ctx.font = `600 ${{Math.round(11 * window.devicePixelRatio)}}px sans-serif`;
    const padEdge = 90 * window.devicePixelRatio;
    if (sx > W - padEdge) {{
      ctx.textAlign = 'right';
      ctx.fillText(tag, sx - r - 4, sy + 4);
    }} else {{
      ctx.textAlign = 'left';
      ctx.fillText(tag, sx + r + 4, sy + 4);
    }}
  }}
  ctx.textAlign = 'left';

  // User position & heading arrow
  if (D.user_pos) {{
    const [ux, uy] = w2s(D.user_pos[0], D.user_pos[1]);
    const hRad = ((D.user_heading || 0) * Math.PI) / 180.0;
    ctx.save();
    ctx.translate(ux, uy);
    ctx.rotate(-hRad);
    // Vision cone
    ctx.beginPath();
    ctx.moveTo(0, 0);
    ctx.arc(0, 0, 26 * window.devicePixelRatio, -0.45, 0.45);
    ctx.closePath();
    ctx.fillStyle = 'rgba(34, 197, 94, 0.28)';
    ctx.fill();
    // Arrow triangle
    const s = 11 * window.devicePixelRatio;
    ctx.beginPath();
    ctx.moveTo(s, 0);
    ctx.lineTo(-s * 0.7, -s * 0.6);
    ctx.lineTo(-s * 0.4, 0);
    ctx.lineTo(-s * 0.7, s * 0.6);
    ctx.closePath();
    ctx.fillStyle = '#4ade80';
    ctx.fill();
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 1.5 * window.devicePixelRatio;
    ctx.stroke();
    ctx.restore();
  }}
}}

let dragging = false, lx = 0, ly = 0;
canvas.addEventListener('mousedown', e => {{ dragging = true; lx = e.clientX; ly = e.clientY; }});
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {{
  if (!dragging) return;
  const dx = (e.clientX - lx) * window.devicePixelRatio;
  const dy = (e.clientY - ly) * window.devicePixelRatio;
  cam.x -= dx / cam.scale;
  cam.y += dy / cam.scale;
  lx = e.clientX; ly = e.clientY;
  draw();
}});
canvas.addEventListener('wheel', e => {{
  e.preventDefault();
  const factor = e.deltaY < 0 ? 1.15 : 0.87;
  cam.scale *= factor;
  draw();
}}, {{ passive: false }});
let pinchDist = null;
canvas.addEventListener('touchstart', e => {{
  if (e.touches.length === 1) {{
    dragging = true;
    lx = e.touches[0].clientX;
    ly = e.touches[0].clientY;
    pinchDist = null;
  }} else if (e.touches.length === 2) {{
    dragging = false;
    pinchDist = Math.hypot(
      e.touches[0].clientX - e.touches[1].clientX,
      e.touches[0].clientY - e.touches[1].clientY
    );
  }}
}}, {{ passive: true }});
canvas.addEventListener('touchmove', e => {{
  e.preventDefault();
  if (e.touches.length === 1 && dragging) {{
    const dx = (e.touches[0].clientX - lx) * window.devicePixelRatio;
    const dy = (e.touches[0].clientY - ly) * window.devicePixelRatio;
    cam.x -= dx / cam.scale;
    cam.y += dy / cam.scale;
    lx = e.touches[0].clientX;
    ly = e.touches[0].clientY;
    draw();
  }} else if (e.touches.length === 2 && pinchDist) {{
    const d = Math.hypot(
      e.touches[0].clientX - e.touches[1].clientX,
      e.touches[0].clientY - e.touches[1].clientY
    );
    if (d > 10) {{
      cam.scale *= d / pinchDist;
      pinchDist = d;
      draw();
    }}
  }}
}}, {{ passive: false }});
window.addEventListener('touchend', () => {{ dragging = false; pinchDist = null; }});
document.getElementById('zIn').onclick = () => {{ cam.scale *= 1.25; draw(); }};
document.getElementById('zOut').onclick = () => {{ cam.scale *= 0.8; draw(); }};
document.getElementById('zReset').onclick = resetCam;

resize();
resetCam();
</script>
</body>
</html>
"""
