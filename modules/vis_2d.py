"""Interactive 2D top-down architectural indoor floor-plan viewer (lightweight Canvas, zoom/pan, routes, icons)."""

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
    """Build a lightweight HTML5 Canvas 2D architectural floor plan with corridor sleeves, icons, and route arrows."""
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
  .hud {{ position: absolute; top: 8px; left: 8px; right: 8px; display: flex; gap: 5px; z-index: 10; flex-wrap: wrap; align-items: center; }}
  .btn {{ background: rgba(255, 255, 255, 0.95); color: #0f294a; border: 1px solid #bfdbfe; border-radius: 7px; padding: 4px 9px; font-size: 11.5px; font-weight: 600; cursor: pointer; box-shadow: 0 2px 5px rgba(15,41,74,0.06); }}
  .btn:hover {{ border-color: #1d4ed8; color: #1d4ed8; background: #eff6ff; }}
  .btn.tog {{ background: rgba(248, 250, 252, 0.92); color: #475569; }}
  .btn.tog.on {{ background: #dbeafe; color: #1d4ed8; border-color: #93c5fd; }}
  .badge {{ position: absolute; bottom: 8px; left: 8px; background: rgba(255, 255, 255, 0.94); border: 1px solid #bfdbfe; border-radius: 8px; padding: 4px 9px; font-size: 11px; color: #1e3a8a; font-weight: 500; }}
  #tip {{ position: absolute; display: none; pointer-events: none; background: rgba(15,41,74,0.94); color: #ffffff; border: 1px solid #60a5fa; border-radius: 7px; padding: 5px 8px; font-size: 11px; z-index: 20; white-space: nowrap; }}
</style>
</head>
<body>
<div id="wrap">
  <div class="hud">
    <button class="btn" id="zIn" title="Zoom In">+ Zoom In</button>
    <button class="btn" id="zOut" title="Zoom Out">- Zoom Out</button>
    <button class="btn" id="zFit" title="Fit map cleanly">Fit</button>
    <button class="btn" id="zReset" title="Reset view">Reset View</button>
    <button class="btn tog on" id="tGrid">Grid</button>
    <button class="btn tog on" id="tLabels">Labels</button>
    <button class="btn tog on" id="tLandmarks">Landmarks</button>
    <button class="btn tog on" id="tPaths">Paths</button>
  </div>
  <canvas id="c"></canvas>
  <div id="tip"></div>
  <div class="badge" id="info">Drag to pan · Scroll to zoom · Scale: {payload["unit"]}</div>
</div>
<script>
const D = {data_json};
const canvas = document.getElementById('c');
const ctx = canvas.getContext('2d');
const tip = document.getElementById('tip');
const dpr = () => window.devicePixelRatio || 1;
let W = 800, H = {height_px};
let opts = {{ grid: true, labels: true, landmarks: true, paths: true }};

// Pre-bake occupancy grid ONCE onto an offscreen canvas (eliminates fillRect loops during zoom/pan)
let occCanvas = null;
(function bakeOcc() {{
  const o = D.occupancy;
  if (!o || !o.data || !o.rows || !o.cols) return;
  const off = document.createElement('canvas');
  off.width = o.cols;
  off.height = o.rows;
  const octx = off.getContext('2d');
  const img = octx.createImageData(o.cols, o.rows);
  const px = img.data;
  for (let r = 0; r < o.rows; r++) {{
    const dstR = o.rows - 1 - r;
    for (let c = 0; c < o.cols; c++) {{
      const val = o.data[r * o.cols + c];
      const idx = (dstR * o.cols + c) * 4;
      if (val === 0) {{
        px[idx] = 239; px[idx + 1] = 246; px[idx + 2] = 255; px[idx + 3] = 242;
      }} else {{
        let adjFree = false;
        if (r > 0 && o.data[(r - 1) * o.cols + c] === 0) adjFree = true;
        else if (r + 1 < o.rows && o.data[(r + 1) * o.cols + c] === 0) adjFree = true;
        else if (c > 0 && o.data[r * o.cols + (c - 1)] === 0) adjFree = true;
        else if (c + 1 < o.cols && o.data[r * o.cols + (c + 1)] === 0) adjFree = true;
        if (adjFree) {{
          px[idx] = 100; px[idx + 1] = 116; px[idx + 2] = 139; px[idx + 3] = 235;
        }} else {{
          px[idx] = 203; px[idx + 1] = 213; px[idx + 2] = 225; px[idx + 3] = 90;
        }}
      }}
    }}
  }}
  octx.putImageData(img, 0, 0);
  occCanvas = off;
}})();

function resize() {{
  const r = canvas.parentElement.getBoundingClientRect();
  W = canvas.width = Math.max(300, Math.floor(r.width * dpr()));
  H = canvas.height = Math.max(240, Math.floor(r.height * dpr()));
  ctx.setTransform(1,0,0,1,0,0);
  draw();
}}
window.addEventListener('resize', resize);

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
const dx0 = Math.max(maxX - minX, 3.0), dy0 = Math.max(maxY - minY, 3.0);
let cam = {{ x: cx0, y: cy0, scale: 1.0 }};
function resetCam() {{
  const sx = (W * 0.74) / dx0;
  const sy = (H * 0.72) / dy0;
  cam = {{ x: cx0, y: cy0, scale: Math.max(4.0, Math.min(sx, sy)) }};
  draw();
}}
function w2s(wx, wy) {{
  return [W * 0.5 + (wx - cam.x) * cam.scale, H * 0.5 - (wy - cam.y) * cam.scale];
}}

const nodeMap = {{}};
for (const n of D.nodes) nodeMap[n.id] = n;

function nodeKind(n) {{
  const cat = String(n.category || '').toLowerCase();
  const nm = String(n.name || '').toLowerCase();
  if (cat.includes('entrance') || cat.includes('exit') || nm.includes('entrance')) return 'entrance';
  if (cat.includes('elevator') || nm.includes('elevator') || nm.includes('lift')) return 'elevator';
  if (cat.includes('stairs') || cat.includes('escalator') || nm.includes('stair')) return 'stairs';
  if (cat.includes('junction') || nm.includes('junction')) return 'junction';
  if (cat.includes('door') || nm.startsWith('door')) return 'door';
  if (cat.includes('corridor') || cat.includes('lobby') || nm.includes('waypoint') || nm.includes('corridor')) return 'corridor';
  return 'room';
}}

function drawArrow(x1, y1, x2, y2, color, sz) {{
  const ang = Math.atan2(y2 - y1, x2 - x1);
  const mx = (x1 + x2) * 0.5, my = (y1 + y2) * 0.5;
  ctx.save();
  ctx.translate(mx, my);
  ctx.rotate(ang);
  ctx.beginPath();
  ctx.moveTo(sz, 0);
  ctx.lineTo(-sz * 0.75, -sz * 0.65);
  ctx.lineTo(-sz * 0.35, 0);
  ctx.lineTo(-sz * 0.75, sz * 0.65);
  ctx.closePath();
  ctx.fillStyle = color;
  ctx.fill();
  ctx.restore();
}}

function drawNodeGlyph(n, sx, sy, isStart, isDest, inRoute) {{
  const sc = dpr();
  const kind = nodeKind(n);
  ctx.save();

  if (isStart) {{
    ctx.beginPath();
    ctx.arc(sx, sy, 14 * sc, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(22,163,74,0.18)';
    ctx.fill();
  }}

  if (isDest) {{
    const pr = 11 * sc;
    const headY = sy - pr * 1.45;
    ctx.beginPath();
    ctx.moveTo(sx, sy);
    ctx.lineTo(sx - pr * 0.78, headY + pr * 0.25);
    ctx.lineTo(sx + pr * 0.78, headY + pr * 0.25);
    ctx.closePath();
    ctx.fillStyle = '#dc2626';
    ctx.fill();
    ctx.beginPath();
    ctx.arc(sx, headY, pr * 0.85, 0, Math.PI * 2);
    ctx.fillStyle = '#dc2626';
    ctx.fill();
    ctx.lineWidth = 2 * sc; ctx.strokeStyle = '#ffffff'; ctx.stroke();
    ctx.beginPath();
    ctx.arc(sx, headY, pr * 0.32, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff'; ctx.fill();
    ctx.restore();
    return;
  }}

  const strokeCol = !n.confirmed ? '#f59e0b' : (inRoute ? '#1d4ed8' : '#1e3a8a');
  if (kind === 'room') {{
    const rw = 18 * sc, rh = 14 * sc;
    ctx.beginPath();
    ctx.roundRect(sx - rw * 0.5, sy - rh * 0.5, rw, rh, 4 * sc);
    ctx.fillStyle = isStart ? '#dcfce7' : (inRoute ? '#dbeafe' : '#ffffff');
    ctx.fill();
    ctx.lineWidth = 2 * sc; ctx.strokeStyle = isStart ? '#16a34a' : strokeCol; ctx.stroke();
    ctx.fillStyle = isStart ? '#16a34a' : '#1d4ed8';
    ctx.beginPath(); ctx.arc(sx, sy, 2.4 * sc, 0, Math.PI * 2); ctx.fill();
  }} else if (kind === 'entrance') {{
    ctx.beginPath(); ctx.roundRect(sx - 9 * sc, sy - 9 * sc, 18 * sc, 18 * sc, 5 * sc);
    ctx.fillStyle = '#16a34a'; ctx.fill();
    ctx.lineWidth = 2 * sc; ctx.strokeStyle = '#ffffff'; ctx.stroke();
    ctx.beginPath(); ctx.moveTo(sx - 3 * sc, sy - 3.5 * sc); ctx.lineTo(sx + 3.5 * sc, sy); ctx.lineTo(sx - 3 * sc, sy + 3.5 * sc);
    ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.8 * sc; ctx.stroke();
  }} else if (kind === 'door') {{
    ctx.beginPath(); ctx.arc(sx, sy, 8 * sc, 0, Math.PI * 2);
    ctx.fillStyle = '#ffffff'; ctx.fill();
    ctx.lineWidth = 1.8 * sc; ctx.strokeStyle = strokeCol; ctx.stroke();
    ctx.beginPath(); ctx.moveTo(sx - 3.5 * sc, sy + 3.5 * sc); ctx.lineTo(sx - 3.5 * sc, sy - 3.5 * sc);
    ctx.arc(sx - 3.5 * sc, sy + 3.5 * sc, 7 * sc, -Math.PI * 0.5, 0);
    ctx.strokeStyle = '#1d4ed8'; ctx.lineWidth = 1.5 * sc; ctx.stroke();
  }} else if (kind === 'junction') {{
    ctx.beginPath();
    ctx.moveTo(sx, sy - 8 * sc); ctx.lineTo(sx + 8 * sc, sy); ctx.lineTo(sx, sy + 8 * sc); ctx.lineTo(sx - 8 * sc, sy);
    ctx.closePath();
    ctx.fillStyle = isStart ? '#16a34a' : '#eff6ff'; ctx.fill();
    ctx.lineWidth = 2 * sc; ctx.strokeStyle = isStart ? '#16a34a' : strokeCol; ctx.stroke();
  }} else if (kind === 'stairs') {{
    ctx.beginPath(); ctx.roundRect(sx - 9 * sc, sy - 9 * sc, 18 * sc, 18 * sc, 4 * sc);
    ctx.fillStyle = '#f5f3ff'; ctx.fill();
    ctx.lineWidth = 2 * sc; ctx.strokeStyle = '#7c3aed'; ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(sx - 4 * sc, sy + 3 * sc); ctx.lineTo(sx - 1 * sc, sy + 3 * sc); ctx.lineTo(sx - 1 * sc, sy);
    ctx.lineTo(sx + 2 * sc, sy); ctx.lineTo(sx + 2 * sc, sy - 3 * sc); ctx.lineTo(sx + 5 * sc, sy - 3 * sc);
    ctx.strokeStyle = '#6d28d9'; ctx.lineWidth = 1.6 * sc; ctx.stroke();
  }} else if (kind === 'elevator') {{
    ctx.beginPath(); ctx.roundRect(sx - 9 * sc, sy - 9 * sc, 18 * sc, 18 * sc, 4 * sc);
    ctx.fillStyle = '#dbeafe'; ctx.fill();
    ctx.lineWidth = 2 * sc; ctx.strokeStyle = '#1d4ed8'; ctx.stroke();
    ctx.fillStyle = '#1d4ed8';
    ctx.beginPath(); ctx.moveTo(sx, sy - 5 * sc); ctx.lineTo(sx - 3 * sc, sy - 1 * sc); ctx.lineTo(sx + 3 * sc, sy - 1 * sc); ctx.closePath(); ctx.fill();
    ctx.beginPath(); ctx.moveTo(sx, sy + 5 * sc); ctx.lineTo(sx - 3 * sc, sy + 1 * sc); ctx.lineTo(sx + 3 * sc, sy + 1 * sc); ctx.closePath(); ctx.fill();
  }} else {{
    ctx.beginPath(); ctx.arc(sx, sy, 5.5 * sc, 0, Math.PI * 2);
    ctx.fillStyle = isStart ? '#16a34a' : (inRoute ? '#1d4ed8' : '#eff6ff'); ctx.fill();
    ctx.lineWidth = 1.8 * sc; ctx.strokeStyle = isStart ? '#ffffff' : (n.confirmed ? '#2563eb' : '#f59e0b'); ctx.stroke();
  }}
  ctx.restore();
}}

function draw() {{
  const sc = dpr();
  ctx.clearRect(0, 0, W, H);
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, W, H);

  if (opts.grid) {{
    const step = Math.max(24 * sc, Math.min(64 * sc, cam.scale));
    ctx.strokeStyle = '#f1f5f9';
    ctx.lineWidth = 1;
    for (let gx = (W * 0.5) % step; gx < W; gx += step) {{ ctx.beginPath(); ctx.moveTo(gx, 0); ctx.lineTo(gx, H); ctx.stroke(); }}
    for (let gy = (H * 0.5) % step; gy < H; gy += step) {{ ctx.beginPath(); ctx.moveTo(0, gy); ctx.lineTo(W, gy); ctx.stroke(); }}
  }}

  if (occCanvas && D.occupancy) {{
    const o = D.occupancy;
    const [x0, yTop] = w2s(o.origin[0], o.origin[1] + o.rows * o.res);
    const [x1, yBot] = w2s(o.origin[0] + o.cols * o.res, o.origin[1]);
    ctx.save();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(occCanvas, x0, yTop, x1 - x0, yBot - yTop);
    ctx.restore();
  }}

  if (opts.paths && D.trajectory.length > 1) {{
    ctx.beginPath();
    D.trajectory.forEach((pt, idx) => {{
      const [sx, sy] = w2s(pt[0], pt[1]);
      if (idx === 0) ctx.moveTo(sx, sy); else ctx.lineTo(sx, sy);
    }});
    ctx.strokeStyle = 'rgba(59, 130, 246, 0.30)';
    ctx.lineWidth = 2 * sc;
    ctx.stroke();
  }}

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

  if (opts.paths) {{
    ctx.save();
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    // Corridor architectural sleeves
    for (const e of D.edges) {{
      if (e.disabled) continue;
      const a = nodeMap[e.u], b = nodeMap[e.v];
      if (!a || !b) continue;
      const [x1, y1] = w2s(a.x, a.y), [x2, y2] = w2s(b.x, b.y);
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
      ctx.strokeStyle = '#cbd5e1';
      ctx.lineWidth = Math.max(9 * sc, Math.min(20 * sc, cam.scale * 0.42));
      ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
      ctx.strokeStyle = '#eff6ff';
      ctx.lineWidth = Math.max(6.5 * sc, Math.min(16 * sc, cam.scale * 0.34));
      ctx.stroke();
    }}

    for (const e of D.edges) {{
      const a = nodeMap[e.u], b = nodeMap[e.v];
      if (!a || !b) continue;
      const [x1, y1] = w2s(a.x, a.y), [x2, y2] = w2s(b.x, b.y);
      const key = e.u + '|' + e.v;
      const isPrim = routePairs.has(key);
      const isAlt = !isPrim && altPairs.has(key);
      ctx.save();
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
      if (e.disabled) {{
        ctx.strokeStyle = '#94a3b8'; ctx.setLineDash([4 * sc, 4 * sc]); ctx.lineWidth = 1.8 * sc; ctx.stroke();
      }} else if (isPrim) {{
        // Rendered prominently below
      }} else if (isAlt) {{
        ctx.strokeStyle = '#f59e0b'; ctx.setLineDash([6 * sc, 4 * sc]); ctx.lineWidth = 2.4 * sc; ctx.stroke();
      }} else {{
        ctx.strokeStyle = e.accessible ? '#93c5fd' : '#8b5cf6';
        if (!e.accessible) ctx.setLineDash([4 * sc, 3 * sc]);
        ctx.lineWidth = 2.0 * sc;
        ctx.stroke();
      }}
      ctx.restore();
    }}

    // Prominent A* blue path with directional arrowheads
    for (let i = 0; i < D.primary_route.length - 1; i++) {{
      const a = nodeMap[D.primary_route[i]], b = nodeMap[D.primary_route[i + 1]];
      if (!a || !b) continue;
      const [x1, y1] = w2s(a.x, a.y), [x2, y2] = w2s(b.x, b.y);
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
      ctx.strokeStyle = '#1d4ed8'; ctx.lineWidth = 5.4 * sc; ctx.stroke();
      ctx.beginPath(); ctx.moveTo(x1, y1); ctx.lineTo(x2, y2);
      ctx.strokeStyle = '#60a5fa'; ctx.lineWidth = 2.2 * sc; ctx.stroke();
      if (Math.hypot(x2 - x1, y2 - y1) > 20 * sc) {{
        drawArrow(x1, y1, x2, y2, '#ffffff', 4.6 * sc);
      }}
    }}
    ctx.restore();
  }}

  const routeSet = new Set(D.primary_route);
  const startId = D.primary_route[0] || null;
  const destId = D.primary_route.length > 1 ? D.primary_route[D.primary_route.length - 1] : null;
  if (opts.landmarks) {{
    for (const n of D.nodes) {{
      const [sx, sy] = w2s(n.x, n.y);
      drawNodeGlyph(n, sx, sy, n.id === startId, n.id === destId, routeSet.has(n.id));
    }}
  }}

  if (opts.labels && opts.landmarks) {{
    const prio = (n) => {{
      if (n.id === startId || n.id === destId) return 0;
      const k = nodeKind(n);
      if (k === 'room' || k === 'entrance' || k === 'elevator' || k === 'stairs') return 1;
      return k === 'junction' || k === 'door' ? 2 : 3;
    }};
    const ordered = [...D.nodes].sort((a, b) => prio(a) - prio(b));
    const placed = [];
    for (const n of D.nodes) {{
      const [nx, ny] = w2s(n.x, n.y);
      placed.push([nx - 10 * sc, ny - 10 * sc, 20 * sc, 20 * sc]);
    }}
    const fs = Math.round(10.5 * sc);
    ctx.font = `600 ${{fs}}px 'Segoe UI', system-ui, sans-serif`;
    const padX = 5 * sc, boxH = 16 * sc;
    for (const n of ordered) {{
      const [sx, sy] = w2s(n.x, n.y);
      if (sx < -40 || sx > W + 40 || sy < -30 || sy > H + 30) continue;
      const tag = n.confirmed ? n.name : `${{n.name}} (auto)`;
      const tw = ctx.measureText(tag).width + padX * 2;
      const cands = [
        [sx + 12 * sc, sy - boxH * 0.5],
        [sx - tw * 0.5, sy - 22 * sc],
        [sx - tw - 12 * sc, sy - boxH * 0.5],
        [sx - tw * 0.5, sy + 11 * sc]
      ];
      let chosen = null;
      for (const [bx, by] of cands) {{
        if (bx < 4 || bx + tw > W - 4 || by < 4 || by + boxH > H - 4) continue;
        let hit = false;
        for (const p of placed) {{
          if (!(bx + tw + 3 < p[0] || bx - 3 > p[0] + p[2] || by + boxH + 2 < p[1] || by - 2 > p[1] + p[3])) {{
            hit = true; break;
          }}
        }}
        if (!hit) {{ chosen = [bx, by]; break; }}
      }}
      if (!chosen) {{
        if (n.id === startId || n.id === destId) {{
          chosen = [Math.max(4, Math.min(W - tw - 4, sx + 12 * sc)), Math.max(4, Math.min(H - boxH - 4, sy - boxH * 0.5))];
        }} else continue;
      }}
      placed.push([chosen[0], chosen[1], tw, boxH]);
      ctx.save();
      ctx.fillStyle = 'rgba(255,255,255,0.92)';
      ctx.strokeStyle = '#cbd5e1';
      ctx.lineWidth = 1 * sc;
      ctx.beginPath(); ctx.roundRect(chosen[0], chosen[1], tw, boxH, 4 * sc); ctx.fill(); ctx.stroke();
      ctx.fillStyle = n.id === destId ? '#991b1b' : (n.id === startId ? '#166534' : '#0f294a');
      ctx.fillText(tag, chosen[0] + padX, chosen[1] + boxH - 4.5 * sc);
      ctx.restore();
    }}
  }}

  // Live user position + directional vision cone
  if (D.user_pos) {{
    const [ux, uy] = w2s(D.user_pos[0], D.user_pos[1]);
    const hRad = ((D.user_heading || 0) * Math.PI) / 180.0;
    ctx.save();
    ctx.translate(ux, uy);
    ctx.rotate(-hRad);
    ctx.beginPath(); ctx.moveTo(0, 0); ctx.arc(0, 0, 26 * sc, -0.45, 0.45); ctx.closePath();
    ctx.fillStyle = 'rgba(29, 78, 216, 0.22)'; ctx.fill();
    const s = 10.5 * sc;
    ctx.beginPath();
    ctx.moveTo(s, 0); ctx.lineTo(-s * 0.7, -s * 0.6); ctx.lineTo(-s * 0.4, 0); ctx.lineTo(-s * 0.7, s * 0.6);
    ctx.closePath();
    ctx.fillStyle = '#1d4ed8'; ctx.fill();
    ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.6 * sc; ctx.stroke();
    ctx.restore();
  }}
}}

let dragging = false, lx = 0, ly = 0;
canvas.addEventListener('mousedown', e => {{ dragging = true; lx = e.clientX; ly = e.clientY; }});
window.addEventListener('mouseup', () => dragging = false);
window.addEventListener('mousemove', e => {{
  const rect = canvas.getBoundingClientRect();
  const mx = (e.clientX - rect.left) * dpr(), my = (e.clientY - rect.top) * dpr();
  if (dragging) {{
    const dx = (e.clientX - lx) * dpr(), dy = (e.clientY - ly) * dpr();
    cam.x -= dx / cam.scale; cam.y += dy / cam.scale;
    lx = e.clientX; ly = e.clientY;
    tip.style.display = 'none';
    draw();
    return;
  }}
  let found = null;
  for (const n of D.nodes) {{
    const [nx, ny] = w2s(n.x, n.y);
    if (Math.hypot(mx - nx, my - ny) <= 14 * dpr()) {{ found = n; break; }}
  }}
  if (found) {{
    tip.innerHTML = `<b>${{found.name}}</b> · ${{found.category || 'Room'}} · Floor ${{found.floor || 'Ground'}}`;
    tip.style.left = Math.min(rect.width - 180, Math.max(8, e.clientX - rect.left + 12)) + 'px';
    tip.style.top = Math.max(40, e.clientY - rect.top - 28) + 'px';
    tip.style.display = 'block';
  }} else tip.style.display = 'none';
}});
canvas.addEventListener('mouseleave', () => {{ tip.style.display = 'none'; }});
canvas.addEventListener('wheel', e => {{
  e.preventDefault();
  cam.scale = Math.max(2.0, Math.min(260.0, cam.scale * (e.deltaY < 0 ? 1.15 : 0.87)));
  draw();
}}, {{ passive: false }});
let pinchDist = null;
canvas.addEventListener('touchstart', e => {{
  if (e.touches.length === 1) {{ dragging = true; lx = e.touches[0].clientX; ly = e.touches[0].clientY; pinchDist = null; }}
  else if (e.touches.length === 2) {{
    dragging = false;
    pinchDist = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
  }}
}}, {{ passive: true }});
canvas.addEventListener('touchmove', e => {{
  e.preventDefault();
  if (e.touches.length === 1 && dragging) {{
    const dx = (e.touches[0].clientX - lx) * dpr(), dy = (e.touches[0].clientY - ly) * dpr();
    cam.x -= dx / cam.scale; cam.y += dy / cam.scale; lx = e.touches[0].clientX; ly = e.touches[0].clientY; draw();
  }} else if (e.touches.length === 2 && pinchDist) {{
    const d = Math.hypot(e.touches[0].clientX - e.touches[1].clientX, e.touches[0].clientY - e.touches[1].clientY);
    if (d > 10) {{ cam.scale *= d / pinchDist; pinchDist = d; draw(); }}
  }}
}}, {{ passive: false }});
window.addEventListener('touchend', () => {{ dragging = false; pinchDist = null; }});
document.getElementById('zIn').onclick = () => {{ cam.scale *= 1.25; draw(); }};
document.getElementById('zOut').onclick = () => {{ cam.scale *= 0.8; draw(); }};
document.getElementById('zFit').onclick = resetCam;
document.getElementById('zReset').onclick = resetCam;
['tGrid', 'tLabels', 'tLandmarks', 'tPaths'].forEach((id, i) => {{
  const keys = ['grid', 'labels', 'landmarks', 'paths'];
  const el = document.getElementById(id);
  el.onclick = () => {{ opts[keys[i]] = !opts[keys[i]]; el.classList.toggle('on', opts[keys[i]]); draw(); }};
}});

resize();
resetCam();
</script>
</body>
</html>
"""
