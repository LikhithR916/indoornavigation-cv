"""Browser-native spoken TTS, earcon tones, and Sonic Compass via Web Speech & Web Audio APIs."""

from __future__ import annotations

import json
from typing import Any


def render_audio_guidance_html(
    instruction_text: str,
    event_kind: str = "idle",  # idle | localized | turn | rerouted | obstacle | arrived
    heading_error_deg: float | None = None,
    enable_tts: bool = False,
    enable_earcons: bool = True,
    enable_sonic_compass: bool = False,
    speech_rate: float = 1.0,
    volume: float = 0.35,
) -> str:
    """Render compact audio-guidance controls + automatic Web Speech / Web Audio feedback."""
    payload: dict[str, Any] = {
        "text": str(instruction_text or "").strip(),
        "event": str(event_kind or "idle"),
        "heading_error": float(heading_error_deg) if heading_error_deg is not None else None,
        "tts": bool(enable_tts),
        "earcons": bool(enable_earcons),
        "compass": bool(enable_sonic_compass),
        "rate": float(max(0.6, min(1.8, speech_rate))),
        "volume": float(max(0.0, min(1.0, volume))),
    }
    data_json = json.dumps(payload)

    return f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body {{ margin: 0; padding: 0; background: #ffffff; color: #0f294a; font-family: 'Segoe UI', system-ui, -apple-system, sans-serif; }}
  .bar {{ display: flex; align-items: center; gap: 8px; padding: 8px 12px; border: 1px solid #bfdbfe; border-radius: 10px; background: #eff6ff; flex-wrap: wrap; }}
  .btn {{ background: #ffffff; color: #0f294a; border: 1px solid #bfdbfe; border-radius: 7px; padding: 5px 10px; font-size: 12px; font-weight: 600; cursor: pointer; }}
  .btn:hover {{ border-color: #1d4ed8; color: #1d4ed8; background: #dbeafe; }}
  .status {{ font-size: 12px; color: #1d4ed8; font-weight: 600; margin-left: auto; }}
</style>
</head>
<body>
<div class="bar">
  <button class="btn" id="btnSpeak">🔊 Speak Step</button>
  <button class="btn" id="btnTestTone">🎵 Test Earcon</button>
  <span class="status" id="audioStatus">Audio ready</span>
</div>
<script>
const CFG = {data_json};
let audioCtx = null;

function ensureCtx() {{
  if (!audioCtx) {{
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (Ctx) audioCtx = new Ctx();
  }}
  if (audioCtx && audioCtx.state === 'suspended') audioCtx.resume();
  return audioCtx;
}}

function beep(freq, ms, vol) {{
  const ctx = ensureCtx();
  if (!ctx) return;
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = 'sine';
  osc.frequency.value = freq;
  const now = ctx.currentTime;
  const dur = Math.max(0.04, ms / 1000.0);
  gain.gain.setValueAtTime(0.001, now);
  gain.gain.exponentialRampToValueAtTime(Math.max(0.02, vol), now + 0.015);
  gain.gain.exponentialRampToValueAtTime(0.001, now + dur);
  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start(now);
  osc.stop(now + dur + 0.02);
}}

function playEarcon(kind) {{
  const v = CFG.volume;
  if (kind === 'localized') beep(880, 140, v);
  else if (kind === 'turn') beep(660, 120, v);
  else if (kind === 'rerouted' || kind === 'obstacle') beep(240, 200, v);
  else if (kind === 'arrived') {{
    beep(600, 120, v);
    setTimeout(() => beep(900, 160, v), 140);
  }}
}}

function speak(text) {{
  if (!text || !('speechSynthesis' in window)) return;
  try {{
    window.speechSynthesis.cancel();
    const u = new SpeechSynthesisUtterance(text);
    u.rate = CFG.rate;
    u.volume = Math.max(0.1, CFG.volume);
    window.speechSynthesis.speak(u);
  }} catch (e) {{}}
}}

document.getElementById('btnSpeak').onclick = () => {{ ensureCtx(); speak(CFG.text); }};
document.getElementById('btnTestTone').onclick = () => {{ ensureCtx(); playEarcon('arrived'); }};

if (CFG.earcons && CFG.event !== 'idle') {{
  playEarcon(CFG.event);
}}
if (CFG.tts && CFG.text) {{
  speak(CFG.text);
}}

// Sonic compass: pitch (300..1100 Hz) & cadence (220..30 ms gap) track heading alignment
let compassTimer = null;
function startSonicCompass() {{
  if (!CFG.compass || CFG.heading_error === null) return;
  let a = Math.abs(CFG.heading_error) % 360;
  if (a > 180) a = 360 - a;
  const score = Math.max(0.0, Math.min(1.0, 1.0 - Math.min(90.0, a) / 90.0));
  const freq = 300 + (1100 - 300) * score;
  const beepMs = Math.round(160 + (90 - 160) * score);
  const gapMs = Math.round(220 + (30 - 220) * score);
  document.getElementById('audioStatus').textContent = `Sonic Compass: err ${{a.toFixed(0)}}° (${{Math.round(freq)}} Hz)`;
  function tick() {{
    beep(freq, beepMs, CFG.volume * 0.75);
    compassTimer = setTimeout(tick, Math.max(120, beepMs + gapMs));
  }}
  tick();
}}
startSonicCompass();
</script>
</body>
</html>
"""
