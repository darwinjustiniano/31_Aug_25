"""
Lightweight per-frame box smoothing & track association for DeepStream objects.

We do NOT parse tensors here (we let your C parser do detections).
We only read NvDsObjectMeta boxes, smooth them, and write back smoothed rects
so nvdsosd renders steadier boxes.

Save as: retinaface_ds.py
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import time
import pyds

import settings as S

@dataclass
class Track:
    tid: int
    x: float; y: float; w: float; h: float
    last: float

class BoxSmoother:
    def __init__(self):
        self.tracks: Dict[int, Track] = {}
        self._next_id = 1

    @staticmethod
    def _iou(a: Tuple[float,float,float,float], b: Tuple[float,float,float,float]) -> float:
        ax1,ay1,aw,ah = a; bx1,by1,bw,bh = b
        ax2, ay2 = ax1+aw, ay1+ah
        bx2, by2 = bx1+bw, by1+bh
        inter_w = max(0.0, min(ax2,bx2)-max(ax1,bx1))
        inter_h = max(0.0, min(ay2,by2)-max(ay1,by1))
        inter = inter_w * inter_h
        if inter <= 0: return 0.0
        a_area = aw*ah; b_area = bw*bh
        return inter / max(1e-6, a_area + b_area - inter)

    def _new_id(self) -> int:
        tid = self._next_id
        self._next_id += 1
        if self._next_id > 1_000_000:
            self._next_id = 1
        return tid

    def _prune_stale(self, now: float):
        stale = [tid for tid,t in self.tracks.items() if (now - t.last) > S.TRACK_STALE_SEC]
        for tid in stale:
            self.tracks.pop(tid, None)

    def process_frame_objects(self, obj_metas: List["pyds.NvDsObjectMeta"]) -> None:
        """
        Mutates obj_metas in place (rect_params) with smoothed geometry.
        """
        if not S.SMOOTH_ENABLE or not obj_metas:
            return

        now = time.time()
        self._prune_stale(now)

        # Build detections list (left/top/width/height)
        dets = []
        for om in obj_metas:
            r = om.rect_params
            dets.append((float(r.left), float(r.top), float(r.width), float(r.height)))

        # First-pass assignment by IOU to existing tracks
        assigned_dets = set()
        assigned_tracks = set()
        matches: List[Tuple[int,int]] = []  # (track_id, det_idx)

        for tid, trk in list(self.tracks.items()):
            # find best det for this track
            best_iou, best_j = 0.0, -1
            for j, d in enumerate(dets):
                if j in assigned_dets: 
                    continue
                iou = self._iou((trk.x, trk.y, trk.w, trk.h), d)
                if iou > best_iou:
                    best_iou, best_j = iou, j
            if best_j >= 0 and best_iou >= S.IOU_MATCH_THRESH:
                matches.append((tid, best_j))
                assigned_dets.add(best_j)
                assigned_tracks.add(tid)

        # Create new tracks for unmatched dets
        for j, d in enumerate(dets):
            if j in assigned_dets:
                continue
            tid = self._new_id()
            x,y,w,h = d
            self.tracks[tid] = Track(tid, x,y,w,h, now)

        # Update matched tracks with EMA smoothing
        for tid, j in matches:
            trk = self.tracks[tid]
            dx,dy,dw,dh = dets[j]
            # EMA
            a_pos  = S.SMOOTH_POS_ALPHA
            a_size = S.SMOOTH_SIZE_ALPHA
            trk.x = (1-a_pos)*trk.x + a_pos*dx
            trk.y = (1-a_pos)*trk.y + a_pos*dy
            trk.w = (1-a_size)*trk.w + a_size*dw
            trk.h = (1-a_size)*trk.h + a_size*dh
            trk.last = now

        # For any tracks created this frame (unmatched), they already hold the raw box

        # Write smoothed boxes back to corresponding object metas.
        # We need another assignment pass so each obj_meta gets the track with max IOU.
        for om in obj_metas:
            r = om.rect_params
            det = (float(r.left), float(r.top), float(r.width), float(r.height))
            best_iou, best_tid = 0.0, None
            for tid, trk in self.tracks.items():
                iou = self._iou((trk.x,trk.y,trk.w,trk.h), det)
                if iou > best_iou:
                    best_iou, best_tid = iou, tid
            if best_tid is not None and best_iou > 0:
                trk = self.tracks[best_tid]
                r.left = trk.x; r.top = trk.y
                r.width = trk.w; r.height = trk.h
                # ensure the rect is filled with OSD defaults
                r.border_width = max(2, int(min(trk.w, trk.h) * 0.01))
                r.has_bg_color = 0  # keep box border only for faces

