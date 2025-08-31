# ds_runner.py — DeepStream pipeline (RetinaFace PGIE + ArcFace SGIE)
# This version removes the web monitoring/control server.
# Landmarks overlay still works (set SHOW_LANDMARKS=True in settings.py).

import os, re, time, signal, threading
import numpy as np
import gi

gi.require_version('Gst', '1.0')
from gi.repository import Gst, GLib

# GTK is optional (enabled via settings).
try:
    gi.require_version('Gtk', '3.0')
    gi.require_version('GdkX11', '3.0')
    gi.require_version('GstVideo', '1.0')
    from gi.repository import Gtk, GdkX11, GstVideo
except Exception:  # headless or GTK not installed
    Gtk = None
    GdkX11 = None
    GstVideo = None

import pyds
import cv2

from resource_monitoring import ResourceOverlay
from settings import (
    # RTSP / decode / display
    LUCKFOX_RTSP_URL, RTSP_CODEC, RTSP_LATENCY_MS,
    NVDEC_ENABLE_MAX_PERF, NVDEC_DISABLE_DPB,
    DS_PGIE_CONFIG, DS_WIDTH, DS_HEIGHT, DS_LIVE_SOURCE, DS_SINK_SYNC,
    DS_ENABLE_PADDING, DS_FORCE_ASPECT_RATIO, DS_USE_EGLTRANSFORM,
    DS_MUX_PUSH_TIMEOUT_USEC,

    # draw style & landmarks
    SHOW_CONFIDENCE, CONF_DECIMALS, CONF_FONT_SIZE,
    MULTI_COLOR_BOXES, COLORS_PALETTE, BOX_COLOR, BOX_THICKNESS,
    SHOW_LANDMARKS, LANDMARK_COLOR, LANDMARK_RADIUS,

    # tracker/smoothing
    KALMAN_Q_POS, KALMAN_Q_SIZE, KALMAN_R_POS, KALMAN_R_SIZE,
    MATCH_IOU_THRESH, TRACK_STALE_SEC,

    # detector tensors / patcher
    DEBUG_TENSORS,
    DS_PGIE_PATCH_ON_START, DS_CFG_PRE_CLUSTER, DS_CFG_NMS_IOU,
    DS_CFG_TOPK, DS_CFG_OUTPUT_TENSOR, DS_CFG_CLUSTER_MODE,

    # recognition
    RECOGNITION_ENABLE, ARCFACE_UID, ARCFACE_BATCH, ARCFACE_OUTPUT_NAME,
    SAVE_CROPS,

    # GUI
    GUI_ENABLE, GUI_WINDOW_TITLE, GUI_DEFAULT_W, GUI_DEFAULT_H,
)

try:
    from settings import DS_OBJ_MIN_CONF
except Exception:
    DS_OBJ_MIN_CONF = None

Recognizer = None
if RECOGNITION_ENABLE:
    from recognizer_ds import RecognizerManager
    Recognizer = RecognizerManager()

# -------------------- RetinaFace priors / decode helpers ----------
IN_SIZE = 640
VAR_XY, VAR_WH = 0.1, 0.2
_SCALES = [(8, [16, 32]), (16, [64, 128]), (32, [256, 512])]

def _make_priors():
    pri=[]
    for s, mins in _SCALES:
        fw=int(np.ceil(IN_SIZE/s)); fh=int(np.ceil(IN_SIZE/s))
        for y in range(fh):
            cy=(y+0.5)*s/IN_SIZE
            for x in range(fw):
                cx=(x+0.5)*s/IN_SIZE
                for m in mins:
                    pri.append([cx,cy,m/IN_SIZE,m/IN_SIZE])
    return np.array(pri, np.float32)

PRIORS=_make_priors(); NUM_PRIORS=PRIORS.shape[0]

# -------------------- PGIE config patcher -------------------------------------

def _parse_sections(lines):
    secs, cur = [], (None,0)
    for i,line in enumerate(lines):
        m = re.match(r'\s*\[([^\]]+)\]\s*$', line)
        if m:
            secs.append(((cur[0].lower() if cur[0] else None), cur[1], i))
            cur = (m.group(1), i)
    secs.append(((cur[0].lower() if cur[0] else None), cur[1], len(lines)))
    return secs


def _apply_overrides(lines, section_name, overrides):
    if not overrides: return lines, False
    secs=_parse_sections(lines); tgt=None
    for name,s,e in secs:
        if name == (section_name or "").lower():
            tgt=(s,e); break
    out=[]; changed=False
    if tgt is None:
        out = lines[:] + [f"\n[{section_name}]"] + [f"{k}={v}" for k,v in overrides.items()]
        return out, True
    s,e=tgt
    out.extend(lines[:s]); out.append(lines[s]); seen=set()
    for i in range(s+1, e):
        line=lines[i]; m=re.match(r'(\s*[^#;\s=]+)\s*=\s*(.*?)\s*$', line)
        if m:
            key=m.group(1).strip(); kl=key.lower()
            if kl in overrides:
                nv=f"{key}={overrides[kl]}"; out.append(nv)
                if nv.strip()!=line.strip(): changed=True
                seen.add(kl)
            else:
                out.append(line)
        else:
            out.append(line)
    for k,v in overrides.items():
        if k not in seen: out.append(f"{k}={v}"); changed=True
    out.extend(lines[e:])
    return out, changed


def _patch_pgie_config(path):
    try:
        lines = open(path, "r", encoding="utf-8").read().splitlines()
    except Exception as e:
        print(f"[PGIE] Skip patch: cannot read {path}: {e}"); return
    if not DS_PGIE_PATCH_ON_START:
        print(f"[PGIE] Config already up to date: {path}"); return
    prop, cls = {}, {}
    if DS_CFG_OUTPUT_TENSOR is not None: prop["output-tensor-meta"]=int(DS_CFG_OUTPUT_TENSOR)
    if DS_CFG_CLUSTER_MODE is not None:  prop["cluster-mode"]=int(DS_CFG_CLUSTER_MODE)
    if DS_CFG_PRE_CLUSTER is not None:   cls["pre-cluster-threshold"]=float(DS_CFG_PRE_CLUSTER)
    if DS_CFG_NMS_IOU is not None:       cls["nms-iou-threshold"]=float(DS_CFG_NMS_IOU)
    if DS_CFG_TOPK is not None:          cls["topk"]=int(DS_CFG_TOPK)
    prop = {k:str(v) for k,v in prop.items()}
    cls  = {k:str(v) for k,v in cls.items()}
    new, ch = _apply_overrides(lines, "property", prop); changed = ch
    new, ch = _apply_overrides(new, "class-attrs-all", cls); changed |= ch
    if not changed:
        print(f"[PGIE] Config already up to date: {path}"); return
    try:
        if not os.path.exists(path + ".bak"):
            open(path+".bak", "w", encoding="utf-8").write("\n".join(lines))
    except Exception: pass
    open(path, "w", encoding="utf-8").write("\n".join(new) + "\n")
    print(f"[PGIE] Patched config: {path}")

# -------------------- pipeline builder ----------------------------------------

def _codec_parts(codec: str):
    return ("rtph264depay","h264parse") if (codec or "").lower()=="h264" else ("rtph265depay","h265parse")


def _decoder_props():
    opts=[]
    if NVDEC_ENABLE_MAX_PERF: opts.append("enable-max-performance=1")
    if NVDEC_DISABLE_DPB:     opts.append("disable-dpb=true")
    return (" " + " ".join(opts)) if opts else ""


def build_pipeline_str():
    depay, parse = _codec_parts(RTSP_CODEC)
    decprop = _decoder_props()
    live = 1 if DS_LIVE_SOURCE else 0
    sync = "true" if DS_SINK_SYNC else "false"
    pad  = 1 if DS_ENABLE_PADDING else 0
    far  = "true" if DS_FORCE_ASPECT_RATIO else "false"
    egl  = "nvegltransform ! " if DS_USE_EGLTRANSFORM else ""
    push_to = int(DS_MUX_PUSH_TIMEOUT_USEC) if DS_MUX_PUSH_TIMEOUT_USEC else 33000

    base = (
        f"nvstreammux name=mux batch-size=1 width={DS_WIDTH} height={DS_HEIGHT} "
        f"live-source={live} enable-padding={pad} batched-push-timeout={push_to} ! "
        f"nvinfer name=pgie config-file-path={DS_PGIE_CONFIG} batch-size=1 ! "
    )

    sgie = ""
    if RECOGNITION_ENABLE:
        sgie_cfg = os.path.join(os.path.dirname(__file__), "sgie_arcface_config.txt")
        sgie = (
            f"nvinfer name=sgie_arcface unique-id={ARCFACE_UID} "
            f"config-file-path={sgie_cfg} batch-size={ARCFACE_BATCH} ! "
        )

    # Leaky queue before sink drops late frames (smooth preview under load).
    tail = (
        "nvvideoconvert ! "
        "nvdsosd name=osd process-mode=0 display-text=1 ! "
        "queue leaky=2 max-size-buffers=1 max-size-time=0 max-size-bytes=0 ! "
        f"{egl}nveglglessink name=sink sync={sync} force-aspect-ratio={far} "
        f"rtspsrc location={LUCKFOX_RTSP_URL} protocols=tcp latency={RTSP_LATENCY_MS} drop-on-latency=true ! "
        f"{depay} ! {parse} ! nvv4l2decoder{decprop} ! "
        "queue leaky=2 max-size-buffers=4 max-size-time=0 max-size-bytes=0 ! mux.sink_0"
    )
    return base + sgie + tail

# -------------------- tensor helpers / OSD probe / run loop -------------------

import ctypes

def _tensor_to_numpy(layer):
    ptr = pyds.get_ptr(layer.buffer)
    dims = layer.inferDims
    shape = tuple(int(dims.d[i]) for i in range(int(dims.numDims)))
    size = 1
    for d in shape: size *= int(d)
    buf = (ctypes.c_float * size).from_address(ptr)
    arr = np.ctypeslib.as_array(buf).reshape(shape)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr.reshape(arr.shape[1], arr.shape[2])
    return arr


def _get_frame_tensor_meta(frame_meta):
    l = frame_meta.frame_user_meta_list
    while l:
        um = pyds.NvDsUserMeta.cast(l.data)
        if um and um.base_meta.meta_type == pyds.NvDsMetaType.NVDSINFER_TENSOR_OUTPUT_META:
            return pyds.NvDsInferTensorMeta.cast(um.user_meta_data)
        l = l.next
    return None

_printed_once = False


def _decode_all(tmeta, fw, fh):
    global _printed_once
    outs={}
    for i in range(int(tmeta.num_output_layers)):
        li = pyds.get_nvds_LayerInfo(tmeta, i)
        name = li.layerName.decode() if isinstance(li.layerName,(bytes,bytearray)) else str(li.layerName)
        outs[name] = _tensor_to_numpy(li)
    if DEBUG_TENSORS and not _printed_once:
        for k,v in outs.items(): print(k,"shape=",v.shape)
        _printed_once=True
    boxes=logits=lm10=None
    for v in outs.values():
        if v.ndim==2 and v.shape[1]==4:  boxes=v.astype(np.float32)
        elif v.ndim==2 and v.shape[1]==2: logits=v.astype(np.float32)
        elif v.ndim==2 and v.shape[1]==10: lm10=v.astype(np.float32)
    if boxes is None or logits is None or lm10 is None:
        return np.zeros((0,4),np.float32), np.zeros((0,),np.float32), np.zeros((0,5,2),np.float32)
    boxes=boxes.reshape(-1,4)[:PRIORS.shape[0]]
    logits=logits.reshape(-1,2)[:PRIORS.shape[0]]
    lm10=lm10.reshape(-1,5,2)[:PRIORS.shape[0]]
    m = np.max(logits,1,keepdims=True); p=np.exp(logits-m); prob=p[:,1]/(p.sum(1)+1e-9)
    cx = PRIORS[:,0] + boxes[:,0]*0.1*PRIORS[:,2]
    cy = PRIORS[:,1] + boxes[:,1]*0.1*PRIORS[:,3]
    w  = PRIORS[:,2] * np.exp(boxes[:,2]*0.2)
    h  = PRIORS[:,3] * np.exp(boxes[:,3]*0.2)
    x1=(cx-0.5*w)*IN_SIZE; y1=(cy-0.5*h)*IN_SIZE
    x2=(cx+0.5*w)*IN_SIZE; y2=(cy+0.5*h)*IN_SIZE
    B=np.stack([x1,y1,x2,y2],1)
    kx = PRIORS[:,0,None] + lm10[:,:,0]*0.1*PRIORS[:,2,None]
    ky = PRIORS[:,1,None] + lm10[:,:,1]*0.1*PRIORS[:,3,None]
    kx = kx*IN_SIZE; ky=ky*IN_SIZE; K=np.stack([kx,ky],2)
    sx,sy = fw/float(IN_SIZE), fh/float(IN_SIZE)
    B[:,[0,2]]*=sx; B[:,[1,3]]*=sy; K[:,:,0]*=sx; K[:,:,1]*=sy
    return B.astype(np.float32), prob.astype(np.float32), K.astype(np.float32)


def _iou(a, B):
    x1=np.maximum(a[0],B[:,0]); y1=np.maximum(a[1],B[:,1])
    x2=np.minimum(a[2],B[:,2]); y2=np.minimum(a[3],B[:,3])
    w=np.clip(x2-x1,0,None); h=np.clip(y2-y1,0,None)
    inter=w*h; aa=(a[2]-a[0])*(a[3]-a[1]); bb=(B[:,2]-B[:,0])*(B[:,3]-B[:,1])
    den=aa+bb-inter; return np.where(den>0, inter/den, 0.0)


def _pick_color(i):
    if MULTI_COLOR_BOXES: b,g,r = COLORS_PALETTE[i%len(COLORS_PALETTE)]
    else: b,g,r = BOX_COLOR
    return (r/255.0, g/255.0, b/255.0)

# --- Kalman tracker / Track classes ------

class KF:
    def __init__(self,cx,cy,w,h):
        import numpy as _np
        self.x=_np.array([cx,cy,w,h,0,0,0,0],dtype=_np.float32)
        self.P=_np.eye(8,dtype=_np.float32)*50
    def predict(self,dt):
        import numpy as _np
        A=_np.eye(8,dtype=_np.float32)
        for i in range(4): A[i,4+i]=dt
        self.x=A@self.x
        Q=_np.diag([KALMAN_Q_POS,KALMAN_Q_POS,KALMAN_Q_SIZE,KALMAN_Q_SIZE,
                    5*KALMAN_Q_POS,5*KALMAN_Q_POS,5*KALMAN_Q_SIZE,5*KALMAN_Q_SIZE]).astype(_np.float32)
        self.P=A@self.P@A.T + Q
    def update(self,z):
        import numpy as _np
        H=_np.zeros((4,8),dtype=_np.float32); H[0,0]=H[1,1]=H[2,2]=H[3,3]=1.0
        R=_np.diag([KALMAN_R_POS,KALMAN_R_POS,KALMAN_R_SIZE,KALMAN_R_SIZE]).astype(_np.float32)
        y=z-(H@self.x); S=H@self.P@H.T + R; K=self.P@H.T@_np.linalg.inv(S)
        self.x=self.x + K@y; self.P=(_np.eye(8,dtype=_np.float32)-K@H)@self.P
    def bbox(self):
        cx,cy,w,h=self.x[:4]; return np.array([cx-0.5*w,cy-0.5*h,cx+0.5*w,cy+0.5*h],np.float32)

class Track:
    __slots__=("id","kf","t")
    def __init__(self, box_xyxy, tid):
        cx=0.5*(box_xyxy[0]+box_xyxy[2]); cy=0.5*(box_xyxy[1]+box_xyxy[3])
        w=max(1.0,box_xyxy[2]-box_xyxy[0]); h=max(1.0,box_xyxy[3]-box_xyxy[1])
        self.kf=KF(cx,cy,w,h); self.t=time.time(); self.id=tid

TRACKS=[]; NEXT_ID=1

def _assign_tracks(ds_boxes):
    global TRACKS, NEXT_ID
    now=time.time()
    TRACKS=[tr for tr in TRACKS if (now-tr.t) < TRACK_STALE_SEC]
    assigned=[]; used=set()
    for i,b in enumerate(ds_boxes):
        best=-1; best_iou=0.0
        for j,tr in enumerate(TRACKS):
            if j in used: continue
            iou=_iou(b, np.stack([tr.kf.bbox()]))
            if iou[0] > best_iou: best_iou=iou[0]; best=j
        if best>=0 and best_iou>=MATCH_IOU_THRESH:
            assigned.append((i,best)); used.add(best)
        else:
            tr=Track(b, NEXT_ID); NEXT_ID = 1 if NEXT_ID>1_000_000 else (NEXT_ID+1)
            TRACKS.append(tr); idx=len(TRACKS)-1
            assigned.append((i,idx)); used.add(idx)
    return assigned


def _get_arcface_embedding_from_obj(obj_meta) -> np.ndarray | None:
    l = obj_meta.obj_user_meta_list
    while l:
        um = pyds.NvDsUserMeta.cast(l.data)
        if um and um.base_meta.meta_type == pyds.NvDsMetaType.NVDSINFER_TENSOR_OUTPUT_META:
            tmeta = pyds.NvDsInferTensorMeta.cast(um.user_meta_data)
            for i in range(int(tmeta.num_output_layers)):
                li = pyds.get_nvds_LayerInfo(tmeta, i)
                name = li.layerName.decode() if isinstance(li.layerName,(bytes,bytearray)) else str(li.layerName)
                if name == ARCFACE_OUTPUT_NAME or (int(li.inferDims.d[0])==1 and int(li.inferDims.d[1])==512):
                    arr = _tensor_to_numpy(li).reshape(-1).astype(np.float32)
                    n = float(np.linalg.norm(arr) + 1e-12)
                    return (arr / n).astype(np.float32)
        l = l.next
    return None


def _add_status_text(batch_meta, frame_meta, fw, fh, text: str):
    if not text: return
    disp = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
    disp.num_labels = 1
    tp = disp.text_params[0]
    tp.display_text = text
    tp.x_offset = 20
    tp.y_offset = int(fh - 30)
    tp.font_params.font_name = "Sans"
    tp.font_params.font_size = 20
    tp.font_params.font_color.set(1.0, 1.0, 1.0, 1.0)
    tp.set_bg_clr = 1
    tp.text_bg_clr.set(0.0, 0.0, 0.0, 0.65)
    pyds.nvds_add_display_meta_to_frame(frame_meta, disp)


def _osd_sink_pad_probe(pad, info, udata):
    buf = info.get_buffer()
    if not buf: return Gst.PadProbeReturn.OK

    batch_meta = pyds.gst_buffer_get_nvds_batch_meta(hash(buf))
    if not batch_meta: return Gst.PadProbeReturn.OK

    l_frame = batch_meta.frame_meta_list
    while l_frame:
        fmeta = pyds.NvDsFrameMeta.cast(l_frame.data)
        fw, fh = float(fmeta.source_frame_width), float(fmeta.source_frame_height)

        if RECOGNITION_ENABLE and Recognizer is not None:
            now = time.time()
            Recognizer.check_reload(now)
            msg = Recognizer.get_status_text(now)
            if msg:
                _add_status_text(batch_meta, fmeta, fw, fh, msg)

        def _frame_bgr_getter():
            surface = pyds.get_nvds_buf_surface(hash(buf), fmeta.batch_id)
            frame_rgba = np.array(surface, copy=True, order='C')
            return cv2.cvtColor(frame_rgba, cv2.COLOR_RGBA2BGR)

        ds_objs=[]; ds_boxes=[]
        l_obj = fmeta.obj_meta_list; idx=0
        while l_obj:
            obj = pyds.NvDsObjectMeta.cast(l_obj.data)
            if (DS_OBJ_MIN_CONF is not None) and (obj.confidence < float(DS_OBJ_MIN_CONF)):
                obj.rect_params.border_width = 0
                obj.rect_params.width = 0.0; obj.rect_params.height = 0.0
                l_obj = l_obj.next; continue
            r,g,b = _pick_color(idx)
            obj.rect_params.border_width = BOX_THICKNESS
            obj.rect_params.border_color.set(r,g,b,1.0)
            if SHOW_CONFIDENCE:
                obj.text_params.display_text = f"{obj.confidence:.{CONF_DECIMALS}f}"
                obj.text_params.font_params.font_size = CONF_FONT_SIZE
                obj.text_params.font_params.font_name = "Sans"
                obj.text_params.set_bg_clr = 1
                obj.text_params.text_bg_clr.set(0,0,0,0.65)
            x1 = obj.rect_params.left; y1 = obj.rect_params.top
            x2 = x1 + obj.rect_params.width; y2 = y1 + obj.rect_params.height
            ds_objs.append(obj); ds_boxes.append(np.array([x1,y1,x2,y2], np.float32)); idx+=1
            l_obj = l_obj.next

        if len(ds_boxes)>0:
            assign = _assign_tracks(ds_boxes)

            if SHOW_LANDMARKS:
                tmeta = _get_frame_tensor_meta(fmeta)
                B=P=K=None
                if tmeta is not None:
                    B,P,K = _decode_all(tmeta, fw, fh)
                    if B.shape[0] > 0:
                        keep = np.where(P >= 0.0)[0]  # RET_SCORE_THRESH applied by PGIE already
                        if keep.size > 0:
                            B = B[keep]; P = P[keep]; K = K[keep]
                        else:
                            B = np.zeros((0,4),np.float32)

            for (i, j) in assign:
                obj = ds_objs[i]; tr = TRACKS[j]; now = time.time()
                dt = max(1/60.0, now - tr.t); tr.t = now
                tr.kf.predict(dt)
                x1,y1,x2,y2 = ds_boxes[i]
                z = np.array([(x1+x2)*0.5,(y1+y2)*0.5,max(1.0,x2-x1),max(1.0,y2-y1)], np.float32)
                tr.kf.update(z)
                sb = tr.kf.bbox()

                obj.rect_params.left   = float(sb[0])
                obj.rect_params.top    = float(sb[1])
                obj.rect_params.width  = float(sb[2]-sb[0])
                obj.rect_params.height = float(sb[3]-sb[1])

                if SHOW_LANDMARKS and 'B' in locals() and B is not None and B.shape[0]>0:
                    disp = pyds.nvds_acquire_display_meta_from_pool(batch_meta)
                    max_c = len(disp.circle_params); disp.num_circles = 0
                    iou = _iou(sb, B)
                    if iou.shape[0]>0:
                        idxb = int(np.argmax(iou)); k5 = K[idxb]
                        Rf = LANDMARK_COLOR[2]/255.0; Gf=LANDMARK_COLOR[1]/255.0; Bf=LANDMARK_COLOR[0]/255.0
                        for k in range(5):
                            if disp.num_circles >= max_c: break
                            c = disp.circle_params[disp.num_circles]
                            c.xc = int(k5[k,0]); c.yc = int(k5[k,1])
                            c.radius = int(max(1, LANDMARK_RADIUS))
                            c.has_bg_color = 1
                            c.bg_color.set(Rf,Gf,Bf,1.0); c.circle_color.set(Rf,Gf,Bf,1.0)
                            disp.num_circles += 1
                        pyds.nvds_add_display_meta_to_frame(fmeta, disp)

                if RECOGNITION_ENABLE and Recognizer is not None:
                    emb = _get_arcface_embedding_from_obj(obj)
                    if emb is not None and emb.shape[0] == 512:
                        diag = float(np.hypot(sb[2]-sb[0], sb[3]-sb[1]))
                        label = Recognizer.process_face(
                            tr.id, emb, now, diag,
                            frame_bgr=None,
                            box_xyxy=sb,
                            frame_bgr_getter=_frame_bgr_getter
                        )
                        if label:
                            prev = obj.text_params.display_text
                            if not isinstance(prev, str): prev = ""
                            obj.text_params.display_text = (f"{prev}  {label}").strip()

        if isinstance(udata, ResourceOverlay): udata.on_frame(batch_meta, fmeta)
        l_frame = l_frame.next

    return Gst.PadProbeReturn.OK

# -------------------- GUI window (optional) -----------------------------------

class PreviewWindow:
    def __init__(self, sink: Gst.Element, on_stop):
        self.sink = sink
        self.on_stop = on_stop
        self.win = Gtk.Window(title=GUI_WINDOW_TITLE)
        self.win.set_default_size(GUI_DEFAULT_W, GUI_DEFAULT_H)
        self.win.connect('delete-event', self._on_delete)

        overlay = Gtk.Overlay()
        self.area = Gtk.DrawingArea()
        overlay.add(self.area)

        btn = Gtk.Button(label='STOP')
        btn.connect('clicked', self._on_clicked)
        btn.set_halign(Gtk.Align.START)
        btn.set_valign(Gtk.Align.START)
        btn.set_margin_start(2)
        btn.set_margin_top(50)
        overlay.add_overlay(btn)

        self.win.add(overlay)
        self.area.connect('realize', self._on_realize)
        self.win.show_all()

    def _on_realize(self, widget):
        if not (GstVideo and GdkX11):
            return
        window = widget.get_window()
        if not window:
            return
        xid = window.get_xid()
        try:
            GstVideo.VideoOverlay.set_window_handle(self.sink, xid)
        except Exception as e:
            print('[GUI] set_window_handle failed:', e)
        try:
            self.sink.set_property('force-aspect-ratio', True)
        except Exception:
            pass

    def _on_clicked(self, *_):
        self.on_stop()

    def _on_delete(self, *_):
        self.on_stop(); return True

# -------------------- run -----------------------------------------------------

def build_and_run():
    _patch_pgie_config(DS_PGIE_CONFIG)
    Gst.init(None)
    pipe = Gst.parse_launch(build_pipeline_str())

    resmon = ResourceOverlay()
    osd = pipe.get_by_name("osd")
    if osd:
        sp = osd.get_static_pad("sink")
        if sp: sp.add_probe(Gst.PadProbeType.BUFFER, _osd_sink_pad_probe, resmon)

    sink = pipe.get_by_name("sink")

    loop = None

    def _stop_everything():
        try: pipe.set_state(Gst.State.NULL)
        except Exception: pass
        if loop is not None:
            try: loop.quit()
            except Exception: pass
        if Gtk:
            try: Gtk.main_quit()
            except Exception: pass

    # Bus handler
    bus = pipe.get_bus(); bus.add_signal_watch()

    def _on_bus(_bus, msg):
        t = msg.type
        if t == Gst.MessageType.ERROR:
            err, dbg = msg.parse_error()
            print("ERROR:", err, "\nDEBUG:", dbg or "")
            _stop_everything()
        elif t == Gst.MessageType.EOS:
            _stop_everything()
        return True

    bus.connect("message", _on_bus)

    # SIGINT (Ctrl+C)
    def _sigint(*_):
        _stop_everything()
    signal.signal(signal.SIGINT, _sigint)

    # Start playback
    pipe.set_state(Gst.State.PLAYING)

    if GUI_ENABLE and Gtk and sink:
        # GTK path (clickable STOP button)
        win = PreviewWindow(sink, _stop_everything)
        try:
            Gtk.main()
        finally:
            resmon.stop()
    else:
        # Headless / non-GTK path
        loop = GLib.MainLoop()
        try:
            loop.run()
        finally:
            resmon.stop()

if __name__ == "__main__":
    build_and_run()

