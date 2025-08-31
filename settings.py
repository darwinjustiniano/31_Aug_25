"""
DeepStream-only settings with RetinaFace detection + ArcFace recognition.

Every knob has a short, plain-English comment. Change values here; you won't
edit the pipeline or the recognition code for day-to-day tuning.
"""

import os

# =============================== CAMERA / RTSP ===============================
LUCKFOX_RTSP_URL = "rtsp://192.168.88.2/live/0"  # RTSP URL of your camera
RTSP_CODEC       = "h265"                        # "h264" or "h265" stream
RTSP_LATENCY_MS  = 40                            # network jitter buffer in ms

# =============================== HW DECODE (NVDEC) ============================
NVDEC_ENABLE_MAX_PERF = True   # push NVDEC to max perf (lower latency)
NVDEC_DISABLE_DPB     = True   # disable ref frames (lower latency)

# =============================== DISPLAY / MUX ================================
DS_WIDTH         = 2304        # nvstreammux canvas width (usually camera width)
DS_HEIGHT        = 1296        # nvstreammux canvas height (usually camera height)
DS_LIVE_SOURCE   = True        # optimize pipeline for live source
DS_SINK_SYNC     = True        # True = steady clocked display, False = lowest-latency
DS_ENABLE_PADDING     = True   # letterbox/pillarbox to preserve aspect
DS_FORCE_ASPECT_RATIO = True   # make sink keep aspect ratio
DS_USE_EGLTRANSFORM   = True   # use nvegltransform before the sink (often smoother)

# =============================== PGIE (RetinaFace) ============================
# Your RetinaFace primary-infer (detector) config — already working for you.
DS_PGIE_CONFIG   = os.path.join(os.path.dirname(__file__), "pgie_retinaface_config.txt")
DEBUG_TENSORS    = True  # print detector tensor shapes once (debug)

# Optionally patch a few DS config keys on startup (so thresholds are editable here)
DS_PGIE_PATCH_ON_START = True
DS_CFG_PRE_CLUSTER     = 0.60   # detector confidence threshold inside DS parser
DS_CFG_NMS_IOU         = 0.50   # IoU for detector NMS inside DS parser
DS_CFG_TOPK            = 1000   # DS parser topK (faces to keep)
DS_CFG_OUTPUT_TENSOR   = 1      # keep detector tensors (1) or drop (0)
DS_CFG_CLUSTER_MODE    = 4      # RetinaFace parser expects 4

# =============================== DRAW STYLE (DETECTION) =======================
SHOW_CONFIDENCE   = False         # draw detector score on each face
CONF_DECIMALS     = 2            # score digits after decimal
CONF_FONT_SIZE    = 10           # font size for detector score text

MULTI_COLOR_BOXES = True         # different color per face if True
BOX_COLOR         = (0, 255, 0)  # single color (BGR) if MULTI_COLOR_BOXES=False
COLORS_PALETTE    = [            # palette used when MULTI_COLOR_BOXES=True
    (0,255,0), (0,200,255), (255,170,0), (255,0,120), (140,0,255),
    (255,80,0), (0,150,255), (0,255,170), (180,255,0), (255,0,0)
]
BOX_THICKNESS     = 3            # rectangle thickness

# Landmarks display is optional. Recognition does NOT depend on landmarks.
SHOW_LANDMARKS   = True         # set True to draw 5 keypoints (for visual aid only)
LANDMARK_COLOR   = (255, 0, 0)   # BGR color for keypoints
LANDMARK_RADIUS  = 2             # radius in px for keypoints

# Hide very weak detections from display only (does not change the detector)
DS_OBJ_MIN_CONF  = 0.65          # e.g., 0.55 to hide weak boxes; None = show all

# =============================== SMOOTHING (DETECTION) ========================
# Kalman filter per face box (makes rectangles stable and less "pulsing")
KALMAN_ENABLE   = True           # enable Kalman smoothing for bounding boxes
KALMAN_Q_POS    = 0.10           # process noise for cx/cy (higher = smoother)
KALMAN_Q_SIZE   = 0.10           # process noise for w/h (higher = smoother)
KALMAN_R_POS    = 2.0            # measurement noise in px for cx/cy
KALMAN_R_SIZE   = 3.0            # measurement noise in px for w/h
MATCH_IOU_THRESH = 0.5          # IOU to associate DS box to an existing track
TRACK_STALE_SEC  = 5.0           # drop a track if not updated after this many seconds

# Decoded detector tensors gating (used for optional landmarks overlay)
RET_SCORE_THRESH = 0.35          # keep detector priors with prob >= this
RET_TOPK         = 1000          # number of detector priors to decode

# =============================== RESOURCE BANNER ==============================
RESMON_ENABLED  = True
RESMON_FONT_NAME           = "Sans"
RESMON_FONT_SIZE           = 18
RESMON_PAD_X               = 14
RESMON_PAD_Y               = 10
RESMON_BAR_HEIGHT          = 0     # 0 = auto (≈ 1.8 * font size)
RESMON_TEXT_BASELINE_DELTA = -30   # vertical nudge for text baseline
RESMON_BAR_BG_RGBA         = (1.0, 1.0, 1.0, 1.0)  # black strip (A=0.6)
RESMON_TEXT_RGBA           = (0.0, 0.0, 0.0, 1.0)   # white text
RESMON_FIELDS              = ("FPS", "GPU", "CPU", "RAM", "TEMP")  # info order
RESMON_TEGR_STATS_INTERVAL_MS = 1000  # tegrastats sampling rate
RESMON_FPS_UPDATE_SEC         = 1.0   # banner fps update interval

# =============================== ARCFACE (RECOGNITION) ========================
RECOGNITION_ENABLE = True  # turn ON/OFF recognition

ARCFACE_ENGINE = os.path.join("/home/wasted_070821/AI_Models", "ms1mv2_r50_fp16.plan")
ARCFACE_UID          = 2              # SGIE unique-id
ARCFACE_BATCH        = 1              # matches your engine (maxBatchSize=1)
ARCFACE_IN_DIMS      = (3, 112, 112)  # C,H,W
ARCFACE_OUTPUT_NAME  = "683"          # 1x512 output blob name
ARCFACE_OPERATE_ON_CLASS_IDS = [0]    # PGIE "face" class id(s)

# Normalize on GPU: (pixel/128)-1  ≈  (pixel-128)/128
ARCFACE_NET_SCALE    = 1.0 / 128.0
ARCFACE_OFFSETS      = (-1.0, -1.0, -1.0)

# -------- Database & online matching --------
FACE_DB_DIR          = os.path.join(os.path.dirname(__file__), "face_db")
STAGING_DIR          = os.path.join(FACE_DB_DIR, "staging")  # filesystem staging for the first N samples
RECOGNITION_THRESH   = 0.60          # accept as known if sim >= this (global fallback)
EMB_EMA_ALPHA        = 0.50          # track-level smoothing of embeddings
LABEL_HOLD_SEC       = 3.0           # don't flip labels too quickly

# -------- Initial creation of NEW people (filesystem staging) --------
UNK_SAMPLES          = 10  # gather this many samples in STAGING before creating person_X
UNK_CAPS_PER_SEC     = 2   # sampling rate for unknown tracks (samples/sec)
UNK_MULTI_STAGGER_MS = 15  # small staggering across tracks
MIN_FACE_DIAGONAL    = 120 # ignore tiny faces when collecting

# -------- Keep learning (known but low confidence) --------
CAPTURE_LOW_SIM_ENABLE = True      # append to a known person directly (no staging) when sim is low
CAPTURE_LOW_SIM_THRESH = 0.60      # if recognized but sim < this, append
CAPTURE_LOW_SIM_RATE   = 2.0       # max samples/sec per track for top-up

# -------- Template gallery controls (for robust matching) --------
TEMPLATES_PER_PERSON = 100          # keep at most K diverse embeddings per person for matching
TEMPLATE_DUP_COS     = 6.0        # reject near-duplicate embeddings (cosine >= this)
MATCH_TOPK           = 3           # use mean of top-K template sims (then max with centroid)

# -------- Storage caps --------
MAX_EMB_PER_PERSON   = 100        # hard cap on embeddings.npy rows (older ones trimmed)
MAX_IMG_PER_PERSON   = 100         # cap on number of saved crop images

# -------- Storage options --------
SAVE_EMBEDDINGS      = True        # store 512D vectors
SAVE_CROPS           = True        # store 112x112 BGR crops
SAVE_CROPS_IN_PERSON_ROOT = True   # save images directly inside the person folder (no subfolder)
ALIGN_WHEN_SAVING    = False       # (optional) placeholder for future alignment

# -------- DB auto-reload --------
DB_AUTORELOAD_SEC    = 60.0        # how often to check the filesystem for changes
DB_STATUS_MSG_SEC    = 5.0         # "UPDATING NEW FILES" banner duration
DB_WATCH_STAGING     = False       # True = reloading also when staging changes (usually noisy)

# Display / mux (smaller timeout = pushes frames faster for live feel)
DS_MUX_PUSH_TIMEOUT_USEC = 20000   # default ~33_000; try 10_000–25_000 for snappier preview

# GUI preview controls
GUI_ENABLE       = True            # set False to run headless (no GTK window)
GUI_WINDOW_TITLE = "DeepStream Face"
GUI_DEFAULT_W    = 1280            # window size (display only; not the decode size)
GUI_DEFAULT_H    = 720

# Phone-friendly HTTP control (open http://<jetson-ip>:8090/ and tap STOP)
HTTP_CONTROL_ENABLE = True
HTTP_CONTROL_PORT   = 8090


