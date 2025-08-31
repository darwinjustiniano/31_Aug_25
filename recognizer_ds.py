"""
ArcFace recognition logic (GPU tensors in, labels out).

- Single folder per person: embeddings.npy, mean.npy, img_*.jpg directly inside.
- Filesystem STAGING for first UNK_SAMPLES, then move into person_X (no leftovers).
- Known but low-sim: append directly to person (no staging), rate-limited.
- Matching = max(centroid_sim, mean(topK template sims)).
- Immediate in-memory update of the gallery on promotion/top-up (no waiting for periodic reload).
- Periodic reload still runs for external edits, but promotions/top-ups no longer trigger it.

Public API used by ds_runner.py:
  RecognizerManager.process_face(track_id, emb512, now, bbox_diag_px,
                                 frame_bgr=None, box_xyxy=None, frame_bgr_getter=None) -> str
  RecognizerManager.check_reload(now)
  RecognizerManager.get_status_text(now) -> str
"""

from __future__ import annotations
import os, time, uuid, glob, shutil
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Callable

import numpy as np
import cv2
import settings as S

# ---------------------------- tiny utils --------------------------------------
def _now() -> float: return time.time()
def _ensure_dir(p: str): os.makedirs(p, exist_ok=True)
def _l2norm(v: np.ndarray) -> np.ndarray:
    v = v.astype(np.float32, copy=False); n = float(np.linalg.norm(v) + 1e-12); return v / n
def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.clip(np.dot(a, b), -1.0, 1.0))

def _clip_box(box, w, h):
    x1,y1,x2,y2 = map(int, box)
    x1 = max(0, min(x1, w-1)); x2 = max(0, min(x2, w-1))
    y1 = max(0, min(y1, h-1)); y2 = max(0, min(y2, h-1))
    if x2 <= x1 or y2 <= y1: return None
    return (x1,y1,x2,y2)

def _crop112_from_frame(frame_bgr: Optional[np.ndarray], box_xyxy) -> Optional[np.ndarray]:
    if frame_bgr is None: return None
    H, W = frame_bgr.shape[:2]
    bb = _clip_box(box_xyxy, W, H)
    if bb is None: return None
    x1,y1,x2,y2 = bb
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0: return None
    try:
        return cv2.resize(crop, (112,112), interpolation=cv2.INTER_AREA)
    except Exception:
        return None

# ---------------------------- DB layer ----------------------------------------
@dataclass
class Person:
    pid: str
    mean: np.ndarray              # (512,)
    count: int                    # rows in embeddings.npy

class FaceDB:
    """
    Folder layout:
      face_db/
        person_0001/
          embeddings.npy   (N,512)
          mean.npy         (512,)
          img_*.jpg        (optional crops)
        staging/
          session_* /
            emb_000.npy, img_000.jpg, ...
    """
    def __init__(self, root: str):
        self.root = root
        _ensure_dir(root)
        _ensure_dir(S.STAGING_DIR)
        self.people: Dict[str, Person] = {}
        self.templates: Dict[str, np.ndarray] = {}
        self._load()

    def _person_dir(self, pid: str) -> str:
        return os.path.join(self.root, pid)

    def _emb_path(self, pid: str) -> str:
        return os.path.join(self._person_dir(pid), "embeddings.npy")

    def _mean_path(self, pid: str) -> str:
        return os.path.join(self._person_dir(pid), "mean.npy")

    def _select_templates(self, embs: np.ndarray) -> np.ndarray:
        """Pick up to TEMPLATES_PER_PERSON diverse unit vectors from embs."""
        embs = np.asarray(embs, dtype=np.float32)
        if embs.shape[0] <= int(S.TEMPLATES_PER_PERSON):
            return embs
        mean = _l2norm(np.mean(embs, axis=0))
        chosen = [mean]
        remaining = embs.copy()
        K = int(S.TEMPLATES_PER_PERSON)
        while len(chosen) < K and remaining.shape[0] > 0:
            sims = np.stack([remaining @ c for c in chosen], axis=1)
            worst = np.argmin(np.max(sims, axis=1))
            chosen.append(remaining[worst])
            remaining = np.delete(remaining, worst, axis=0)
        return np.stack(chosen[:K], axis=0)

    def _load_person(self, pid: str):
        pdir = self._person_dir(pid)
        if not os.path.isdir(pdir): return
        emb_p = self._emb_path(pid)
        if os.path.exists(emb_p):
            try:
                embs = np.load(emb_p).astype(np.float32)
                if embs.ndim != 2 or embs.shape[1] != 512: return
                mean = _l2norm(np.mean(embs, axis=0))
                np.save(self._mean_path(pid), mean)
                self.people[pid] = Person(pid=pid, mean=mean, count=int(embs.shape[0]))
                self.templates[pid] = self._select_templates(embs)
            except Exception:
                pass

    def _load(self):
        self.people.clear(); self.templates.clear()
        for name in sorted(os.listdir(self.root)):
            if name == os.path.basename(S.STAGING_DIR):  # skip staging
                continue
            if os.path.isdir(self._person_dir(name)):
                self._load_person(name)

    # ---------- public API ----------
    def reload(self):
        self._load()

    def all_means(self) -> List[Tuple[str, np.ndarray]]:
        return [(p.pid, p.mean) for p in self.people.values()]

    def all_templates(self) -> Dict[str, np.ndarray]:
        return dict(self.templates)

    def get_mean_and_templates(self, pid: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        p = self.people.get(pid)
        return (p.mean if p else None, self.templates.get(pid))

    def _next_person_id(self) -> str:
        i = 1
        while True:
            pid = f"person_{i}"
            if pid not in self.people and not os.path.exists(self._person_dir(pid)):
                return pid
            i += 1

    def _enforce_caps(self, pid: str):
        emb_p = self._emb_path(pid)
        if os.path.exists(emb_p):
            try:
                arr = np.load(emb_p).astype(np.float32)
                maxn = int(S.MAX_EMB_PER_PERSON)
                if arr.shape[0] > maxn:
                    np.save(emb_p, arr[-maxn:])
            except Exception:
                pass
        imgs = sorted(glob.glob(os.path.join(self._person_dir(pid), "img_*.jpg")), key=os.path.getmtime)
        if len(imgs) > int(S.MAX_IMG_PER_PERSON):
            for p in imgs[:-int(S.MAX_IMG_PER_PERSON)]:
                try: os.remove(p)
                except Exception: pass

    def _append_embeddings_dedup(self, pid: str, embs_new: np.ndarray):
        pdir = self._person_dir(pid); _ensure_dir(pdir)
        embs_new = np.asarray(embs_new, dtype=np.float32)
        emb_p = self._emb_path(pid)

        if os.path.exists(emb_p):
            try: embs_old = np.load(emb_p).astype(np.float32)
            except Exception: embs_old = np.zeros((0,512), np.float32)
        else:
            embs_old = np.zeros((0,512), np.float32)

        # reject near-duplicates vs current set
        for e in embs_new:
            if embs_old.shape[0] > 0:
                if float(np.max(embs_old @ e)) >= float(S.TEMPLATE_DUP_COS):
                    continue
            embs_old = np.vstack([embs_old, e.reshape(1,-1)]) if embs_old.size else e.reshape(1,-1)

        # save back, recompute mean & templates, enforce caps
        np.save(emb_p, embs_old)
        mean = _l2norm(np.mean(embs_old, axis=0))
        np.save(self._mean_path(pid), mean)
        self.people[pid] = Person(pid=pid, mean=mean, count=int(embs_old.shape[0]))
        self.templates[pid] = self._select_templates(embs_old)
        self._enforce_caps(pid)

    def add_embeddings(self, pid: str, embeds: np.ndarray):
        self._append_embeddings_dedup(pid, embeds)

    def add_crop_image(self, pid: str, img112_bgr: Optional[np.ndarray]):
        if img112_bgr is None: return
        pdir = self._person_dir(pid); _ensure_dir(pdir)
        fn = os.path.join(pdir, f"img_{int(time.time()*1000)}.jpg")
        try: cv2.imwrite(fn, img112_bgr)
        except Exception: pass
        self._enforce_caps(pid)

    def create_person_from_embs(self, embeds: np.ndarray) -> str:
        pid = self._next_person_id()
        self._append_embeddings_dedup(pid, embeds)
        return pid

# ---------------------------- Track state -------------------------------------
@dataclass
class TrackState:
    track_id: int
    emb_smooth: Optional[np.ndarray] = None
    last_label: Optional[str] = None
    last_label_change: float = field(default_factory=_now)

    # Unknown sampling (filesystem staging)
    last_sample_t: float = 0.0
    session_path: Optional[str] = None
    sample_idx: int = 0

    # Known top-up
    last_topup_t: float = 0.0

# ---------------------------- Recognizer --------------------------------------
class RecognizerManager:
    def __init__(self):
        self.db = FaceDB(S.FACE_DB_DIR)
        self.people_means = self.db.all_means()
        self.people_templates = self.db.all_templates()
        self.tracks: Dict[int, TrackState] = {}

        # DB watch state
        self._last_scan_t: float = 0.0
        self._last_seen_mtime: float = 0.0
        self._status_until: float = 0.0

        # reload once at startup (banner)
        self._reload_db(reason="startup")
        self._last_seen_mtime = self._scan_latest_mtime()
        self._last_scan_t = _now()

    # ------------ public API ------------
    def process_face(
        self,
        track_id: int,
        embed_512: np.ndarray,
        now: float,
        bbox_diag_px: float,
        frame_bgr: Optional[np.ndarray] = None,
        box_xyxy: Optional[np.ndarray] = None,
        frame_bgr_getter: Optional[Callable[[], np.ndarray]] = None,
    ) -> str:
        ts = self.tracks.get(track_id)
        if ts is None:
            ts = self.tracks.setdefault(track_id, TrackState(track_id=track_id))

        e = _l2norm(embed_512.reshape(-1))
        ts.emb_smooth = e if ts.emb_smooth is None else _l2norm(float(S.EMB_EMA_ALPHA)*e + (1.0-float(S.EMB_EMA_ALPHA))*ts.emb_smooth)

        label, sim = self._match(ts.emb_smooth)

        # Label hysteresis
        if label and ts.last_label == label:
            ts.last_label_change = now
        elif label and (ts.last_label is None or now - ts.last_label_change >= S.LABEL_HOLD_SEC):
            ts.last_label = label; ts.last_label_change = now
        elif (not label) and ts.last_label and (now - ts.last_label_change < S.LABEL_HOLD_SEC):
            label = ts.last_label
        else:
            ts.last_label = label; ts.last_label_change = now

        # ---------------- Unknown staging ----------------
        if (label is None) and (bbox_diag_px >= float(S.MIN_FACE_DIAGONAL)):
            min_dt = 1.0 / max(1e-3, float(S.UNK_CAPS_PER_SEC))
            stagger = (int(track_id) % 5) * (float(S.UNK_MULTI_STAGGER_MS) / 1000.0)
            if (now - ts.last_sample_t) >= (min_dt + stagger):
                ts.last_sample_t = now
                if ts.session_path is None:
                    sess = f"session_{track_id}_{int(now)}_{uuid.uuid4().hex[:6]}"
                    ts.session_path = os.path.join(S.STAGING_DIR, sess)
                    _ensure_dir(ts.session_path); ts.sample_idx = 0

                # save embedding
                if S.SAVE_EMBEDDINGS:
                    fn = os.path.join(ts.session_path, f"emb_{ts.sample_idx:06d}.npy")
                    np.save(fn, ts.emb_smooth.astype(np.float32))

                # lazy crop copy only when saving
                if S.SAVE_CROPS:
                    fb = frame_bgr if frame_bgr is not None else (frame_bgr_getter() if frame_bgr_getter else None)
                    img112 = _crop112_from_frame(fb, box_xyxy)
                    if img112 is not None:
                        fn_img = os.path.join(ts.session_path, f"img_{ts.sample_idx:06d}.jpg")
                        try: cv2.imwrite(fn_img, img112)
                        except Exception: pass

                ts.sample_idx += 1

            # promote when enough samples
            if ts.session_path is not None:
                emb_files = sorted(glob.glob(os.path.join(ts.session_path, "emb_*.npy")))
                if len(emb_files) >= int(S.UNK_SAMPLES):
                    embs=[]
                    for ef in emb_files:
                        try: embs.append(np.load(ef).astype(np.float32))
                        except Exception: pass
                    if embs:
                        embs = np.stack([_l2norm(e) for e in embs], axis=0)
                        new_pid = self.db.create_person_from_embs(embs)

                        # move all images to the new person folder, then remove session
                        for jpg in glob.glob(os.path.join(ts.session_path, "img_*.jpg")):
                            try:
                                shutil.move(jpg, os.path.join(self.db._person_dir(new_pid), os.path.basename(jpg)))
                            except Exception:
                                pass
                        try: shutil.rmtree(ts.session_path, ignore_errors=True)
                        except Exception: pass

                        # ---- immediate in-memory integration (no full reload) ----
                        self._integrate_person_in_memory(new_pid, banner=True)

                        ts.session_path = None
                        ts.sample_idx = 0
                        label = new_pid  # show the newly created ID right away

        # ---------------- Known but low sim -> direct top-up ----------------
        if (label is not None) and S.CAPTURE_LOW_SIM_ENABLE and (sim is not None) and (sim < float(S.CAPTURE_LOW_SIM_THRESH)):
            if (now - ts.last_topup_t) >= (1.0 / max(1e-3, float(S.CAPTURE_LOW_SIM_RATE))):
                ts.last_topup_t = now
                self.db.add_embeddings(label, ts.emb_smooth.reshape(1, -1))
                if S.SAVE_CROPS:
                    fb = frame_bgr if frame_bgr is not None else (frame_bgr_getter() if frame_bgr_getter else None)
                    img112 = _crop112_from_frame(fb, box_xyxy)
                    if img112 is not None:
                        self.db.add_crop_image(label, img112)
                # ---- immediate in-memory refresh for this person ----
                self._integrate_person_in_memory(label, banner=False)

        return f"{label} {sim:.2f}" if label is not None and sim is not None else ("Unknown" if label is None else label)

    def check_reload(self, now: float):
        # Periodic reload for external edits only (not for our own promotions/top-ups)
        if (now - self._last_scan_t) < float(S.DB_AUTORELOAD_SEC):
            return
        self._last_scan_t = now
        latest = self._scan_latest_mtime()
        if self._last_seen_mtime == 0.0 or latest > self._last_seen_mtime:
            self._last_seen_mtime = latest
            self._reload_db(reason="filesystem change")

    def get_status_text(self, now: float) -> str:
        return "UPDATING NEW FILES" if now < self._status_until else ""

    # -------- internals --------
    def _reload_db(self, reason: str):
        self.db.reload()
        self.people_means = self.db.all_means()
        self.people_templates = self.db.all_templates()
        self._status_until = _now() + float(S.DB_STATUS_MSG_SEC)
        print(f"[DB] Reloaded ({reason}). People: {len(self.people_means)}")

    def _integrate_person_in_memory(self, pid: str, banner: bool):
        mean, temps = self.db.get_mean_and_templates(pid)
        if mean is None: return
        # replace/append mean for this pid
        self.people_means = [(p, m) for (p, m) in self.people_means if p != pid] + [(pid, mean)]
        if temps is not None:
            self.people_templates[pid] = temps
        if banner:
            self._status_until = _now() + float(S.DB_STATUS_MSG_SEC)
        print(f"[DB] Integrated in-memory: {pid} (mean+templates). People: {len(self.people_means)}")

    def _scan_latest_mtime(self) -> float:
        latest = 0.0
        for root, dirs, files in os.walk(S.FACE_DB_DIR):
            base = os.path.basename(root)
            if (base == os.path.basename(S.STAGING_DIR)) and (not bool(S.DB_WATCH_STAGING)):
                continue
            for f in files:
                fl = f.lower()
                if fl.endswith((".npy", ".npz", ".jpg", ".jpeg", ".png")):
                    try:
                        m = os.path.getmtime(os.path.join(root, f))
                        if m > latest: latest = m
                    except Exception:
                        pass
        return latest

    def _match(self, emb: np.ndarray) -> Tuple[Optional[str], Optional[float]]:
        if not self.people_means: return (None, None)

        best_pid = None
        best_score = -1.0
        for pid, centroid in self.people_means:
            s_centroid = _cosine(emb, centroid)
            temps = self.people_templates.get(pid)
            if temps is not None and temps.size > 0:
                sims = temps @ emb
                k = min(int(S.MATCH_TOPK), sims.shape[0])
                s_templates = float(np.mean(np.sort(sims)[-k:])) if k > 0 else float(np.max(sims))
                score = max(s_centroid, s_templates)
            else:
                score = s_centroid
            if score > best_score:
                best_score, best_pid = score, pid

        if best_score >= float(S.RECOGNITION_THRESH):
            return (best_pid, best_score)
        return (None, best_score)

