"""Pedometer and compass dead-reckoning bridge for physical walking between visual anchors."""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any


@dataclass
class DeadReckoningSnapshot:
    """Estimated metric position maintained between visual SLAM/QR fixes."""

    pos_xy: tuple[float, float] | None
    heading_deg: float
    unanchored_steps: int
    estimated_drift_m: float
    mode: str  # "visual_anchor" | "dead_reckoning" | "uninitialized"


class AccelerometerStepDetector:
    """Detect walking steps from 3-axis phone accelerometer readings."""

    def __init__(
        self,
        threshold_mps2: float = 1.45,
        min_step_interval_s: float = 0.32,
        gravity_alpha: float = 0.90,
    ) -> None:
        self.threshold_mps2 = float(threshold_mps2)
        self.min_step_interval_s = float(min_step_interval_s)
        self.gravity_alpha = float(gravity_alpha)
        self._gravity = 9.81
        self._armed = True
        self._last_step_ts = -1.0
        self.total_steps = 0

    def reset(self) -> None:
        self._gravity = 9.81
        self._armed = True
        self._last_step_ts = -1.0
        self.total_steps = 0

    def update(self, ax: float, ay: float, az: float, timestamp_s: float) -> bool:
        """Process one acceleration sample (m/s^2); return True when a new step is counted."""
        mag = math.sqrt(float(ax) ** 2 + float(ay) ** 2 + float(az) ** 2)
        self._gravity = self.gravity_alpha * self._gravity + (1.0 - self.gravity_alpha) * mag
        dyn = mag - self._gravity

        step_fired = False
        if self._armed and dyn >= self.threshold_mps2:
            if self._last_step_ts < 0 or (float(timestamp_s) - self._last_step_ts) >= self.min_step_interval_s:
                self.total_steps += 1
                self._last_step_ts = float(timestamp_s)
                self._armed = False
                step_fired = True
        elif not self._armed and dyn <= 0.35 * self.threshold_mps2:
            self._armed = True
        return step_fired


class StepDeadReckoning:
    """Propagate user (x, y) via stride + heading during blank-wall visual dropouts."""

    def __init__(self, stride_length_m: float = 0.65) -> None:
        self.stride_length_m = max(0.25, float(stride_length_m))
        self.pos_xy: tuple[float, float] | None = None
        self.heading_deg: float = 0.0
        self.unanchored_steps: int = 0
        self.last_anchor_ts: float = 0.0
        self.compass_offset_deg: float = 0.0

    def reset(self) -> None:
        self.pos_xy = None
        self.heading_deg = 0.0
        self.unanchored_steps = 0
        self.last_anchor_ts = 0.0

    def set_stride_length(self, stride_length_m: float) -> None:
        self.stride_length_m = max(0.25, float(stride_length_m))

    def set_visual_anchor(
        self,
        pos_xy: tuple[float, float],
        heading_deg: float | None = None,
    ) -> DeadReckoningSnapshot:
        """Reset dead-reckoning drift to a confident visual ORB/QR/OCR pose."""
        self.pos_xy = (float(pos_xy[0]), float(pos_xy[1]))
        if heading_deg is not None:
            self.heading_deg = float(heading_deg)
        self.unanchored_steps = 0
        self.last_anchor_ts = time.perf_counter()
        return self.snapshot(mode="visual_anchor")

    def advance_steps(
        self,
        steps: int = 1,
        heading_deg: float | None = None,
    ) -> DeadReckoningSnapshot:
        """Propagate position forward by `steps` strides along current or given heading."""
        if heading_deg is not None:
            self.heading_deg = float(heading_deg)
        if self.pos_xy is None:
            return self.snapshot(mode="uninitialized")

        n_steps = max(0, int(steps))
        if n_steps > 0:
            dist = n_steps * self.stride_length_m
            rad = math.radians(self.heading_deg)
            self.pos_xy = (
                round(self.pos_xy[0] + dist * math.cos(rad), 4),
                round(self.pos_xy[1] + dist * math.sin(rad), 4),
            )
            self.unanchored_steps += n_steps
        return self.snapshot(mode="dead_reckoning")

    def snapshot(self, mode: str | None = None) -> DeadReckoningSnapshot:
        if self.pos_xy is None:
            resolved_mode = "uninitialized"
        elif mode is not None:
            resolved_mode = mode
        else:
            resolved_mode = "dead_reckoning" if self.unanchored_steps > 0 else "visual_anchor"
        # Conservative 15% per-step stride/heading drift bound estimate
        drift = round(self.unanchored_steps * self.stride_length_m * 0.15, 2)
        return DeadReckoningSnapshot(
            pos_xy=self.pos_xy,
            heading_deg=round(self.heading_deg, 1),
            unanchored_steps=self.unanchored_steps,
            estimated_drift_m=drift,
            mode=resolved_mode,
        )


def render_mobile_sensor_hud_html(stride_length_m: float = 0.65) -> str:
    """Render mobile browser compass & accelerometer pedometer live telemetry card."""
    stride = max(0.25, float(stride_length_m))
    return f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body {{
    margin: 0; padding: 0; background: transparent; color: #0f294a;
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
  }}
  .box {{
    display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 8px;
    background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 10px; padding: 8px 12px;
  }}
  .btn {{
    background: #1d4ed8; color: #ffffff; border: none; border-radius: 8px;
    padding: 7px 12px; font-size: 12px; font-weight: 600; cursor: pointer;
  }}
  .btn:hover {{ background: #1e40af; }}
  .stat {{ font-size: 12px; color: #334155; }}
  .stat b {{ color: #1d4ed8; }}
</style>
</head>
<body>
<div class="box">
  <button class="btn" id="permBtn">Enable Phone Sensors</button>
  <span class="stat">Heading: <b id="hdg">--°</b></span>
  <span class="stat">Steps: <b id="steps">0</b> (~<b id="dist">0.0</b>m)</span>
  <span class="stat" id="sec">Ready</span>
</div>
<script>
(() => {{
  const stride = {stride:.3f};
  const hdgEl = document.getElementById('hdg');
  const stepsEl = document.getElementById('steps');
  const distEl = document.getElementById('dist');
  const secEl = document.getElementById('sec');
  const permBtn = document.getElementById('permBtn');

  if (!window.isSecureContext) {{
    secEl.textContent = 'HTTPS required on mobile';
    secEl.style.color = '#fbbf24';
  }}

  let steps = 0, grav = 9.81, armed = true, lastStepTs = 0;
  function startListeners() {{
    window.addEventListener('deviceorientation', (e) => {{
      const h = (typeof e.webkitCompassHeading === 'number')
        ? e.webkitCompassHeading
        : (typeof e.alpha === 'number' ? (360 - e.alpha) % 360 : null);
      if (h !== null) hdgEl.textContent = Math.round(h) + '°';
    }});
    window.addEventListener('devicemotion', (e) => {{
      const acc = e.accelerationIncludingGravity;
      if (!acc || acc.x === null) return;
      const mag = Math.hypot(acc.x || 0, acc.y || 0, acc.z || 0);
      grav = 0.9 * grav + 0.1 * mag;
      const dyn = mag - grav;
      const now = performance.now();
      if (armed && dyn >= 1.45 && (now - lastStepTs) >= 320) {{
        steps += 1;
        lastStepTs = now;
        armed = false;
        stepsEl.textContent = String(steps);
        distEl.textContent = (steps * stride).toFixed(1);
      }} else if (!armed && dyn <= 0.5) {{
        armed = true;
      }}
    }});
    secEl.textContent = 'Sensors active';
    secEl.style.color = '#4ade80';
  }}

  permBtn.onclick = async () => {{
    try {{
      if (typeof DeviceOrientationEvent !== 'undefined' && typeof DeviceOrientationEvent.requestPermission === 'function') {{
        const res = await DeviceOrientationEvent.requestPermission();
        if (res !== 'granted') {{ secEl.textContent = 'Compass denied'; return; }}
      }}
      if (typeof DeviceMotionEvent !== 'undefined' && typeof DeviceMotionEvent.requestPermission === 'function') {{
        await DeviceMotionEvent.requestPermission();
      }}
      startListeners();
    }} catch (err) {{
      secEl.textContent = 'Sensor error';
    }}
  }};

  if (typeof DeviceOrientationEvent === 'undefined' || typeof DeviceOrientationEvent.requestPermission !== 'function') {{
    if (window.isSecureContext) startListeners();
  }}
}})();
</script>
</body>
</html>
"""


def nearest_node_to_xy(
    pos_xy: tuple[float, float],
    locations: dict[str, dict[str, Any]],
    floor: str | None = None,
) -> str | None:
    """Return closest graph location_id to a dead-reckoned 2D coordinate."""
    best_id: str | None = None
    best_dist = float("inf")
    for lid, loc in locations.items():
        if floor and loc.get("floor") != floor:
            continue
        if loc.get("x") is None or loc.get("y") is None:
            continue
        d = math.hypot(float(loc["x"]) - pos_xy[0], float(loc["y"]) - pos_xy[1])
        if d < best_dist:
            best_dist = d
            best_id = lid
    return best_id
