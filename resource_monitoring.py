"""
GPU resource banner for DeepStream (nvdsosd). Provides ResourceOverlay.
"""

from __future__ import annotations
import re, threading, time, subprocess, shutil
from typing import List, Dict
import pyds
import settings as S

class ResourceOverlay:
    def __init__(self):
        self._lock = threading.Lock()
        self._stats: Dict[str, str] = {"GPU": None, "CPU": None, "RAM": None, "TEMP": None}
        self._fps_val = 0.0
        self._fps_ctr = 0
        self._fps_t0  = time.time()
        self._stop    = False
        self._thread  = None
        if S.RESMON_ENABLED:
            self._start_tegrastats()

    # ---------------- tegrastats ----------------
    def _start_tegrastats(self):
        def _parse(line: str):
            gpu = re.search(r"GR3D_FREQ\s+(\d+)%", line)
            emc = re.search(r"EMC_FREQ\s+(\d+)%", line) or re.search(r"EMC\s+(\d+)%", line)
            ram = re.search(r"RAM\s+(\d+)/(\d+)MB", line)
            cpu = re.search(r"CPU\s+\[(.*?)\]", line)
            temp = re.search(r"GPU@(\d+)C", line) or re.search(r"gpu\s*=\s*(\d+)C", line)
            with self._lock:
                if gpu: self._stats["GPU"] = f"{gpu.group(1)}%"
                if emc: self._stats["EMC"] = f"{emc.group(1)}%"
                if ram: self._stats["RAM"] = f"{ram.group(1)}/{ram.group(2)}MB"
                if cpu:
                    vals = re.findall(r"(\d+)%@", cpu.group(1))
                    if vals:
                        avg = sum(map(int, vals)) // max(1, len(vals))
                        self._stats["CPU"] = f"{avg}%"
                if temp: self._stats["TEMP"] = f"{temp.group(1)}C"

        def _worker():
            cmd = shutil.which("tegrastats")
            if not cmd: return
            proc = subprocess.Popen([cmd, "--interval", str(S.RESMON_TEGR_STATS_INTERVAL_MS)],
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, bufsize=1)
            try:
                for line in proc.stdout:
                    if self._stop: break
                    _parse(line.strip())
            except Exception:
                pass
            finally:
                try: proc.terminate()
                except Exception: pass

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True

    # ---------------- per-frame display ----------------
    def _update_fps(self):
        self._fps_ctr += 1
        now = time.time()
        if now - self._fps_t0 >= max(0.2, float(S.RESMON_FPS_UPDATE_SEC)):
            with self._lock:
                self._fps_val = self._fps_ctr / (now - self._fps_t0)
            self._fps_ctr = 0
            self._fps_t0 = now

    def _field_strings(self) -> List[str]:
        with self._lock:
            stats = dict(self._stats)
            fps = self._fps_val
        out = []
        for key in S.RESMON_FIELDS:
            if key == "FPS":
                out.append(f"FPS: {fps:.1f}")
            else:
                val = stats.get(key)
                if val: out.append(f"{key}: {val}")
        return out

    def on_frame(self, batch_meta: "pyds.NvDsBatchMeta", frame_meta: "pyds.NvDsFrameMeta"):
        if not S.RESMON_ENABLED: return
        self._update_fps()

        w = int(frame_meta.source_frame_width)
        # draw bar
        disp = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
        bar_h = int(S.RESMON_BAR_HEIGHT or int(S.RESMON_FONT_SIZE * 1.8))
        disp.num_rects = 1
        rp = disp.rect_params[0]
        rp.left = 0; rp.top = 0; rp.width = w; rp.height = bar_h
        r,g,b,a = S.RESMON_BAR_BG_RGBA
        rp.has_bg_color = 1
        rp.border_width = 0
        rp.bg_color.set(r, g, b, a)

        # labels
        fields = self._field_strings()
        disp.num_labels = len(fields)
        step = w // max(1, len(fields))
        for i, text in enumerate(fields):
            tp = disp.text_params[i]
            tp.display_text = text
            tp.x_offset = S.RESMON_PAD_X + step * i
            tp.y_offset = bar_h + S.RESMON_TEXT_BASELINE_DELTA
            tp.font_params.font_name = S.RESMON_FONT_NAME
            tp.font_params.font_size = S.RESMON_FONT_SIZE
            fr,fg,fb,fa = S.RESMON_TEXT_RGBA
            tp.font_params.font_color.set(fr, fg, fb, fa)
            tp.set_bg_clr = 0

        pyds.nvds_add_display_meta_to_frame(frame_meta, disp)

