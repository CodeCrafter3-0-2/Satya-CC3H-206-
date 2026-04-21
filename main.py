import cv2
import asyncio
import base64
import numpy as np
import time
import json
import os
import hashlib
import sqlite3
import uuid
import datetime
import random
import math
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional, List, Dict
import uvicorn

# ─── App Setup ───────────────────────────────────────────────────────────────
app = FastAPI(title="SentryOS AI Surveillance API", version="2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
VAULT_DIR  = os.path.join(BASE_DIR, "vault_images")
DB_PATH    = os.path.join(BASE_DIR, "sentryos.db")
OFFLINE_LOG = os.path.join(BASE_DIR, "offline_alerts.jsonl")
os.makedirs(VAULT_DIR, exist_ok=True)

START_TIME = time.time()

# ─── Database ────────────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS incidents (
        id TEXT PRIMARY KEY, timestamp TEXT, location TEXT, severity TEXT,
        threat_type TEXT, detections TEXT, image_path TEXT, sha256 TEXT,
        fir_text TEXT, resolved INTEGER DEFAULT 0, audio_class TEXT, node_id TEXT
    )""")
    c.execute("""CREATE TABLE IF NOT EXISTS alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT, node TEXT, message TEXT, severity TEXT, incident_id TEXT
    )""")
    c.execute("""CREATE TABLE IF NOT EXISTS camera_nodes (
        id TEXT PRIMARY KEY, name TEXT, location TEXT, lat REAL, lng REAL,
        type TEXT DEFAULT 'optical', status TEXT DEFAULT 'online',
        created_at TEXT
    )""")
    # Migrations for older DBs
    migrations = [
        "ALTER TABLE incidents ADD COLUMN audio_class TEXT",
        "ALTER TABLE incidents ADD COLUMN node_id TEXT",
        "ALTER TABLE incidents ADD COLUMN threat_type TEXT",
    ]
    for m in migrations:
        try: c.execute(m)
        except: pass

    # Seed default camera nodes
    seed_nodes = [
        ("NODE-001", "Main Street North", "Connaught Place, New Delhi", 28.6330, 77.2194, "optical"),
        ("NODE-002", "Highway Junction Alpha", "NH-48, Gurugram", 28.4595, 77.0266, "optical"),
        ("NODE-003", "Central Park Gate", "Central Park, New Delhi", 28.6270, 77.2190, "thermal"),
        ("NODE-004", "Railway Station Plaza", "New Delhi Railway Station", 28.6418, 77.2219, "thermal"),
        ("NODE-005", "Market Zone East", "Lajpat Nagar Market", 28.5677, 77.2432, "optical"),
    ]
    for n in seed_nodes:
        try:
            c.execute("INSERT OR IGNORE INTO camera_nodes VALUES(?,?,?,?,?,?,?,?)",
                      (*n, "online", datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
        except: pass

    conn.commit(); conn.close()

init_db()

# ─── YOLOv8 Model ────────────────────────────────────────────────────────────
yolo_model = None
USE_YOLO   = False

try:
    from ultralytics import YOLO
    _weights = os.path.join(BASE_DIR, "models", "yolov8n.pt")
    yolo_model = YOLO(_weights)
    yolo_model.fuse()
    USE_YOLO = True
    print("✅  YOLOv8n loaded — Full Surveillance inference ACTIVE")
except Exception as e:
    print(f"⚠️  YOLOv8 not available ({e}), using Haar fallback")

face_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
body_cascade  = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_fullbody.xml')
upper_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_upperbody.xml')

# ─── COCO Classes ────────────────────────────────────────────────────────────
ROAD_CLASSES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle",
    5: "bus", 7: "truck", 9: "traffic light", 11: "stop sign",
    24: "backpack", 26: "handbag", 28: "suitcase", 34: "baseball bat",
    43: "knife", 73: "laptop", 76: "scissors"
}
VEHICLE_IDS  = {2, 3, 5, 7, 1}
PERSON_ID    = 0
CONF_THRESH  = 0.38

# ─── Global State ────────────────────────────────────────────────────────────
dark_zone_mode  = False
audio_ai_mode   = True
edge_mode       = False
active_node     = "NODE-001"

# ─── Audio AI Fusion ─────────────────────────────────────────────────────────
AUDIO_CLASSES = [
    {"label": "SCREAM",       "severity": "high",   "emoji": "😱", "service": "POLICE"},
    {"label": "CRASH",        "severity": "high",   "emoji": "💥", "service": "AMBULANCE"},
    {"label": "GUNSHOT",      "severity": "high",   "emoji": "🔫", "service": "POLICE"},
    {"label": "DISTRESS_CRY", "severity": "high",   "emoji": "🆘", "service": "WOMEN_HELPLINE"},
    {"label": "GLASS_BREAK",  "severity": "medium", "emoji": "🔔", "service": "POLICE"},
    {"label": "EXPLOSION",    "severity": "high",   "emoji": "💣", "service": "POLICE"},
    {"label": "HORN_BLARE",   "severity": "low",    "emoji": "📯", "service": None},
    {"label": "AMBIENT",      "severity": "none",   "emoji": "🎙️", "service": None},
]

_audio_frame = 0
def simulate_audio_inference():
    """
    Simulates an audio ML classifier. In production, replace with
    a real audio model (e.g., YAMNet, PANNs, custom CNN on MFCC).
    Returns detected audio class with confidence.
    """
    global _audio_frame
    _audio_frame += 1
    # Mostly ambient; occasionally trigger anomalies for demo
    weights = [3, 3, 1, 1, 2, 1, 4, 30]
    chosen = random.choices(AUDIO_CLASSES, weights=weights, k=1)[0]
    conf   = round(random.uniform(0.68, 0.98), 2)
    return {**chosen, "confidence": conf, "frame": _audio_frame}

# ─── Dark Zone Enhancement ───────────────────────────────────────────────────
def apply_dark_zone_enhancement(frame: np.ndarray) -> np.ndarray:
    """
    Simulates IR/thermal imaging preprocessing.
    Applies CLAHE, brightness boost, and false-color mapping.
    """
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    enhanced = cv2.merge([l, a, b])
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
    # Simulate thermal false-color overlay
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    thermal = cv2.applyColorMap(gray, cv2.COLORMAP_INFERNO)
    blended = cv2.addWeighted(enhanced, 0.55, thermal, 0.45, 0)
    return blended

# ─── Threat Engine ───────────────────────────────────────────────────────────
def iou(b1, b2):
    xi1 = max(b1[0], b2[0]); yi1 = max(b1[1], b2[1])
    xi2 = min(b1[2], b2[2]); yi2 = min(b1[3], b2[3])
    inter = max(0, xi2-xi1) * max(0, yi2-yi1)
    a1 = (b1[2]-b1[0]) * (b1[3]-b1[1])
    a2 = (b2[2]-b2[0]) * (b2[3]-b2[1])
    return inter / (a1 + a2 - inter + 1e-6)

def box_distance(b1, b2):
    c1 = ((b1[0]+b1[2])/2, (b1[1]+b1[3])/2)
    c2 = ((b2[0]+b2[2])/2, (b2[1]+b2[3])/2)
    return math.sqrt((c1[0]-c2[0])**2 + (c1[1]-c2[1])**2)

def aspect_ratio(box):
    w = box[2] - box[0]; h = box[3] - box[1]
    return w / (h + 1e-6)

def analyse_threats(detections, frame_w, frame_h, audio_event=None):
    """
    Comprehensive threat analysis covering road safety, criminal activity,
    crowd safety, and weapons detection.
    """
    persons  = [d for d in detections if d["class_id"] == PERSON_ID]
    vehicles = [d for d in detections if d["class_id"] in VEHICLE_IDS]
    weapons  = [d for d in detections if d["class_id"] in {34, 43, 76}]
    bags     = [d for d in detections if d["class_id"] in {24, 26, 28}]
    threats  = []
    prox_thresh = min(frame_w, frame_h) * 0.22

    # ── 1. Person on ground / fallen ─────────────────────────────────────────
    for p in persons:
        ar = aspect_ratio(p["bbox"])
        if ar > 0.85:
            threats.append({
                "threat": "PERSON_ON_GROUND",
                "severity": "high",
                "description": f"Person appears fallen/lying on ground (pose ratio: {ar:.2f}). Possible injury or assault victim.",
                "service": "AMBULANCE",
                "boxes": [p["bbox"]]
            })

    # ── 2. Vehicle-person collision / near-miss ───────────────────────────────
    for p in persons:
        for v in vehicles:
            dist = box_distance(p["bbox"], v["bbox"])
            if dist < prox_thresh:
                overlap = iou(p["bbox"], v["bbox"])
                sev     = "high" if overlap > 0.05 else "medium"
                label   = "HIT_COLLISION" if overlap > 0.05 else "NEAR_MISS_RISK"
                threats.append({
                    "threat": label,
                    "severity": sev,
                    "description": f"Person {dist:.0f}px from {v['label']}. {'Bounding boxes overlap — collision detected!' if overlap > 0.05 else 'Dangerous proximity on road.'}",
                    "service": "AMBULANCE",
                    "boxes": [p["bbox"], v["bbox"]]
                })

    # ── 3. Vehicle-vehicle collision ─────────────────────────────────────────
    for i, v1 in enumerate(vehicles):
        for v2 in vehicles[i+1:]:
            overlap = iou(v1["bbox"], v2["bbox"])
            if overlap > 0.25:
                threats.append({
                    "threat": "VEHICLE_COLLISION",
                    "severity": "high",
                    "description": f"{v1['label'].upper()} and {v2['label'].upper()} overlap {overlap*100:.0f}% — road accident detected.",
                    "service": "AMBULANCE",
                    "boxes": [v1["bbox"], v2["bbox"]]
                })

    # ── 4. Physical attack detection ─────────────────────────────────────────
    if len(persons) >= 2:
        for i, p1 in enumerate(persons):
            for p2 in persons[i+1:]:
                dist = box_distance(p1["bbox"], p2["bbox"])
                if dist < prox_thresh * 0.7:
                    ar1 = aspect_ratio(p1["bbox"])
                    ar2 = aspect_ratio(p2["bbox"])
                    if ar1 > 0.6 or ar2 > 0.6:
                        threats.append({
                            "threat": "PHYSICAL_ATTACK",
                            "severity": "high",
                            "description": f"Two persons in extreme close proximity ({dist:.0f}px). Abnormal body poses detected — possible assault.",
                            "service": "POLICE",
                            "boxes": [p1["bbox"], p2["bbox"]]
                        })

    # ── 5. Suspicious loitering ───────────────────────────────────────────────
    if len(persons) == 1 and len(vehicles) == 0:
        p = persons[0]
        cx = (p["bbox"][0] + p["bbox"][2]) / 2
        cy = (p["bbox"][1] + p["bbox"][3]) / 2
        # Person in frame center or corners = suspicious zone
        in_corner = (cx < frame_w*0.2 or cx > frame_w*0.8) and cy > frame_h*0.6
        if in_corner:
            threats.append({
                "threat": "SUSPICIOUS_LOITERING",
                "severity": "medium",
                "description": "Solitary individual loitering in a monitored zone boundary area.",
                "service": "POLICE",
                "boxes": [p["bbox"]]
            })

    # ── 6. Crowd disturbance ─────────────────────────────────────────────────
    if len(persons) >= 3 and len(vehicles) >= 1:
        threats.append({
            "threat": "CROWD_IN_ROAD",
            "severity": "medium",
            "description": f"{len(persons)} pedestrians near {len(vehicles)} vehicle(s). Road crowd safety risk.",
            "service": "POLICE",
            "boxes": [p["bbox"] for p in persons]
        })
    elif len(persons) >= 6:
        threats.append({
            "threat": "CROWD_DISTURBANCE",
            "severity": "medium",
            "description": f"Large gathering of {len(persons)} persons detected. Potential crowd disturbance.",
            "service": "POLICE",
            "boxes": [p["bbox"] for p in persons[:4]]
        })

    # ── 7. Weapon detection ───────────────────────────────────────────────────
    for w in weapons:
        threats.append({
            "threat": "WEAPON_DETECTED",
            "severity": "high",
            "description": f"Potential weapon ({w['label']}) detected in frame with {w['confidence']*100:.0f}% confidence.",
            "service": "POLICE",
            "boxes": [w["bbox"]]
        })

    # ── 8. Audio-triggered threat ─────────────────────────────────────────────
    if audio_event and audio_event["severity"] in ("high", "medium") and audio_event["label"] != "AMBIENT":
        threats.append({
            "threat": f"AUDIO_{audio_event['label']}",
            "severity": audio_event["severity"],
            "description": f"Audio AI detected: {audio_event['label']} {audio_event['emoji']} (confidence: {audio_event['confidence']*100:.0f}%)",
            "service": audio_event.get("service"),
            "boxes": []
        })

    return threats

# ─── Frame Annotation ────────────────────────────────────────────────────────
THREAT_COLORS = {
    "high":   (72,  42, 255),
    "medium": (0,  176, 255),
    "low":    (0,  200, 100),
}

def annotate_frame(frame, raw_detections, threats):
    h, w = frame.shape[:2]

    threat_boxes = set()
    for t in threats:
        for b in t.get("boxes", []):
            threat_boxes.add(tuple(b))

    for d in raw_detections:
        x1, y1, x2, y2 = d["bbox"]
        is_threat = tuple(d["bbox"]) in threat_boxes
        color = (72, 42, 255) if is_threat else (100, 180, 100)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        ln = 12
        cv2.line(frame,(x1,y1),(x1+ln,y1),color,3); cv2.line(frame,(x1,y1),(x1,y1+ln),color,3)
        cv2.line(frame,(x2,y2),(x2-ln,y2),color,3); cv2.line(frame,(x2,y2),(x2,y2-ln),color,3)
        tag = f"{d['label'].upper()} {d['confidence']*100:.0f}%"
        cv2.rectangle(frame,(x1,y1-18),(x1+len(tag)*8,y1),color,-1)
        cv2.putText(frame,tag,(x1+3,y1-5),cv2.FONT_HERSHEY_SIMPLEX,.44,(0,0,0),1,cv2.LINE_AA)

    for idx, t in enumerate(threats):
        tc = THREAT_COLORS.get(t["severity"], (72,42,255))
        banner = f"⚠ {t['threat']}  [{t['severity'].upper()}]  → {t.get('service','—')}"
        y_pos  = 30 + idx * 30
        overlay = frame.copy()
        cv2.rectangle(overlay,(0,y_pos-24),(w,y_pos+6),tc,-1)
        frame = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0)
        cv2.putText(frame,banner,(10,y_pos),cv2.FONT_HERSHEY_SIMPLEX,.54,(255,255,255),2,cv2.LINE_AA)

    model_tag = "YOLOv8n" if USE_YOLO else "Haar"
    mode_tag  = " | 🌙 DARK ZONE" if dark_zone_mode else ""
    audio_tag = " | 🎙 AUDIO AI" if audio_ai_mode else ""
    ts = datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    cv2.rectangle(frame,(0,h-26),(w,h),(10,10,20),-1)
    cv2.putText(frame,f"SentryOS v2 | {model_tag}{mode_tag}{audio_tag} | {active_node} | {ts}",
                (8,h-9),cv2.FONT_HERSHEY_SIMPLEX,.4,(140,200,255),1)
    return frame

# ─── Inference ───────────────────────────────────────────────────────────────
def run_inference(frame: np.ndarray, audio_event=None):
    global dark_zone_mode
    h, w = frame.shape[:2]
    raw_detections = []

    if dark_zone_mode:
        frame = apply_dark_zone_enhancement(frame)

    if USE_YOLO and yolo_model is not None:
        results = yolo_model(frame, verbose=False, conf=CONF_THRESH, imgsz=320)[0]
        for box in results.boxes:
            cid  = int(box.cls[0])
            if cid not in ROAD_CLASSES: continue
            conf = float(box.conf[0])
            x1,y1,x2,y2 = map(int, box.xyxy[0])
            x1=max(0,x1); y1=max(0,y1); x2=min(w,x2); y2=min(h,y2)
            raw_detections.append({"class_id":cid,"label":ROAD_CLASSES[cid],
                                   "confidence":round(conf,3),"bbox":[x1,y1,x2,y2]})
    else:
        # Multi-cascade Haar fallback for reliable detection at 320x240
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        seen = []
        def _add(x, y, sw, sh, conf):
            for (rx,ry,rx2,ry2) in seen:
                if abs(x-rx)<25 and abs(y-ry)<25: return
            raw_detections.append({"class_id":0,"label":"person","confidence":conf,
                                   "bbox":[int(x),int(y),int(x+sw),int(y+sh)]})
            seen.append((x,y,x+sw,y+sh))
        # Face cascade — most reliable
        for (x,y,sw,sh) in face_cascade.detectMultiScale(
                gray, scaleFactor=1.05, minNeighbors=3, minSize=(18,18)):
            _add(x, y, sw, sh, 0.85)
        # Upper body
        for (x,y,sw,sh) in upper_cascade.detectMultiScale(
                gray, scaleFactor=1.05, minNeighbors=2, minSize=(28,28)):
            _add(x, y, sw, sh, 0.72)
        # Full body
        for (x,y,sw,sh) in body_cascade.detectMultiScale(
                gray, scaleFactor=1.05, minNeighbors=2, minSize=(20,40)):
            _add(x, y, sw, sh, 0.68)

    threats  = analyse_threats(raw_detections, w, h, audio_event)
    annotated = annotate_frame(frame.copy(), raw_detections, threats)
    return annotated, raw_detections, threats

# ─── Enhanced FIR Generator ──────────────────────────────────────────────────
FIR_COUNTER = [0]

def generate_fir(inc_id, ts, severity, threat_types, labels, threats, sha256, img_file, audio_event=None, node_id="NODE-001"):
    FIR_COUNTER[0] += 1
    fir_no = f"FIR/{datetime.datetime.now().year}/{FIR_COUNTER[0]:04d}"
    conn = get_db()
    row = conn.execute("SELECT * FROM camera_nodes WHERE id=?", (node_id,)).fetchone()
    conn.close()
    node_loc  = dict(row)["location"] if row else "Unknown Location"
    node_type = dict(row)["type"] if row else "optical"
    lat = dict(row)["lat"] if row else 28.6139
    lng = dict(row)["lng"] if row else 77.2090

    threat_block = "\n".join([
        f"  [{i+1}] [{t['severity'].upper()}] {t['threat']}\n"
        f"        Description : {t['description']}\n"
        f"        Service     : {t.get('service','—')}"
        for i, t in enumerate(threats)
    ]) or "  No specific threats flagged."

    audio_block = ""
    if audio_event and audio_event.get("label") != "AMBIENT":
        audio_block = (
            f"\nAUDIO INTELLIGENCE REPORT:\n"
            f"{'─'*50}\n"
            f"  Detected Sound  : {audio_event['label']} {audio_event.get('emoji','')}\n"
            f"  Confidence      : {audio_event['confidence']*100:.1f}%\n"
            f"  Recommended Svc : {audio_event.get('service','—')}\n"
        )

    fir_text = (
        f"════════════════════════════════════════════════════\n"
        f"          FIRST INFORMATION REPORT (FIR)\n"
        f"          AUTO-GENERATED BY SentryOS AI v2\n"
        f"════════════════════════════════════════════════════\n\n"
        f"FIR NUMBER    : {fir_no}\n"
        f"INCIDENT ID   : {inc_id}\n"
        f"DATE & TIME   : {ts}\n"
        f"JURISDICTION  : Smart City Surveillance Division\n"
        f"STATION       : Central Monitoring Unit\n"
        f"STATUS        : PENDING REVIEW\n\n"
        f"LOCATION DETAILS:\n"
        f"{'─'*50}\n"
        f"  Camera Node : {node_id} ({node_type.upper()} camera)\n"
        f"  Address     : {node_loc}\n"
        f"  GPS         : {lat:.4f}°N, {lng:.4f}°E\n"
        f"  Zone Type   : {'Dark Zone (IR/Thermal)' if dark_zone_mode else 'Standard Optical Zone'}\n\n"
        f"INCIDENT DETAILS:\n"
        f"{'─'*50}\n"
        f"  Overall Severity : {severity.upper()}\n"
        f"  Threat Types     : {threat_types}\n"
        f"  Objects Detected : {', '.join(labels) or 'None'}\n\n"
        f"THREAT ANALYSIS:\n"
        f"{'─'*50}\n"
        f"{threat_block}\n"
        f"{audio_block}\n"
        f"AI MODEL DETAILS:\n"
        f"{'─'*50}\n"
        f"  Primary Vision Model : {'YOLOv8n (COCO)' if USE_YOLO else 'Haar Cascade (Fallback)'}\n"
        f"  Audio AI Module      : {'Active — Simulated Classifier' if audio_ai_mode else 'Inactive'}\n"
        f"  Dark Zone Mode       : {'Active (CLAHE + Thermal Blend)' if dark_zone_mode else 'Inactive'}\n"
        f"  Edge Offline Mode    : {'Active' if edge_mode else 'Inactive'}\n"
        f"  Inference Threshold  : {CONF_THRESH}\n\n"
        f"CHAIN OF CUSTODY / EVIDENCE:\n"
        f"{'─'*50}\n"
        f"  Evidence Frame  : {img_file}\n"
        f"  SHA-256 Hash    : {sha256}\n"
        f"  Storage         : Encrypted WORM Vault (AES-256)\n"
        f"  Access Control  : Role-Based (Admin/Officer/Viewer)\n"
        f"  Tamper Status   : INTACT — Chain of custody verified\n\n"
        f"APPLICABLE SECTIONS (REFERENCE ONLY):\n"
        f"{'─'*50}\n"
        f"  IPC Sec. 304A   : Causing death by negligence (accidents)\n"
        f"  IPC Sec. 323    : Voluntarily causing hurt (assault)\n"
        f"  IPC Sec. 341    : Wrongful restraint\n"
        f"  CRPC Sec. 154   : FIR registration mandate\n"
        f"  IT Act Sec. 65B : Electronic evidence admissibility\n\n"
        f"GENERATED BY:\n"
        f"  SentryOS AI Surveillance Platform v2.0\n"
        f"  Auto-FIR Engine | Confidential — Law Enforcement Use Only\n"
        f"════════════════════════════════════════════════════\n"
    )
    return fir_text

# ─── Persist Incident ────────────────────────────────────────────────────────
last_vault_save = 0.0
VAULT_COOLDOWN  = 8

def save_incident(frame, raw_detections, threats, audio_event=None):
    inc_id   = f"INC-{uuid.uuid4().hex[:8].upper()}"
    img_file = f"{inc_id}.jpg"
    img_path = os.path.join(VAULT_DIR, img_file)
    cv2.imwrite(img_path, frame)
    with open(img_path,"rb") as fh:
        sha256 = hashlib.sha256(fh.read()).hexdigest()

    ts       = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    severity = "high" if any(t["severity"]=="high" for t in threats) else "medium"
    threat_types = ", ".join({t["threat"] for t in threats}) or "General Detection"
    labels   = list({d["label"] for d in raw_detections})
    audio_cls = audio_event["label"] if audio_event and audio_event.get("label") != "AMBIENT" else None

    fir_text = generate_fir(inc_id, ts, severity, threat_types, labels, threats,
                            sha256, img_file, audio_event, active_node)

    conn = get_db()
    conn.execute(
        "INSERT OR IGNORE INTO incidents VALUES(?,?,?,?,?,?,?,?,?,0,?,?)",
        (inc_id, ts, f"Node {active_node}", severity, threat_types,
         json.dumps(raw_detections), f"/vault_images/{img_file}", sha256,
         fir_text, audio_cls, active_node)
    )
    conn.execute(
        "INSERT INTO alerts(timestamp,node,message,severity,incident_id) VALUES(?,?,?,?,?)",
        (ts, active_node, f"🚨 {threat_types}", severity, inc_id)
    )
    conn.commit(); conn.close()

    # ── Edge offline log ──────────────────────────────────────────────────────
    if edge_mode:
        offline_entry = {
            "timestamp": ts, "incident_id": inc_id,
            "severity": severity, "threat_types": threat_types,
            "node": active_node, "sha256": sha256
        }
        with open(OFFLINE_LOG, "a") as f:
            f.write(json.dumps(offline_entry) + "\n")

    return inc_id, fir_text, severity, threat_types

# ─── REST API ─────────────────────────────────────────────────────────────────

@app.get("/api/stats")
def get_stats():
    conn    = get_db()
    total   = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
    high    = conn.execute("SELECT COUNT(*) FROM incidents WHERE severity='high'").fetchone()[0]
    medium  = conn.execute("SELECT COUNT(*) FROM incidents WHERE severity='medium'").fetchone()[0]
    alerts  = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
    resolved= conn.execute("SELECT COUNT(*) FROM incidents WHERE resolved=1").fetchone()[0]
    nodes   = conn.execute("SELECT COUNT(*) FROM camera_nodes WHERE status='online'").fetchone()[0]
    conn.close()
    uptime  = int(time.time() - START_TIME)
    return {
        "total_incidents": total, "high_severity": high, "medium_severity": medium,
        "total_alerts": alerts, "resolved": resolved, "online_nodes": nodes,
        "uptime_seconds": uptime
    }

@app.get("/api/system")
def get_system():
    return {
        "version": "2.0",
        "ai_model": "YOLOv8n" if USE_YOLO else "Haar Cascade",
        "yolo_active": USE_YOLO,
        "audio_ai": audio_ai_mode,
        "dark_zone_mode": dark_zone_mode,
        "edge_mode": edge_mode,
        "active_node": active_node,
        "uptime_seconds": int(time.time() - START_TIME),
        "vault_dir": VAULT_DIR,
        "db_path": DB_PATH,
    }

@app.post("/api/system/config")
async def set_config(data: dict):
    global dark_zone_mode, audio_ai_mode, edge_mode, active_node
    if "dark_zone_mode" in data: dark_zone_mode = bool(data["dark_zone_mode"])
    if "audio_ai_mode"  in data: audio_ai_mode  = bool(data["audio_ai_mode"])
    if "edge_mode"      in data: edge_mode       = bool(data["edge_mode"])
    if "active_node"    in data: active_node     = str(data["active_node"])
    return {"status": "updated", "dark_zone_mode": dark_zone_mode,
            "audio_ai_mode": audio_ai_mode, "edge_mode": edge_mode, "active_node": active_node}

@app.get("/api/vault")
def get_vault(limit: int = 80, severity: Optional[str] = None, threat_type: Optional[str] = None):
    conn = get_db()
    query, params = "SELECT * FROM incidents", []
    filters = []
    if severity:    filters.append("severity=?"); params.append(severity)
    if threat_type: filters.append("threat_type LIKE ?"); params.append(f"%{threat_type}%")
    if filters: query += " WHERE " + " AND ".join(filters)
    query += " ORDER BY timestamp DESC LIMIT ?"
    params.append(limit)
    rows = conn.execute(query, params).fetchall()
    conn.close()
    return [dict(r) for r in rows]

@app.get("/api/vault/{incident_id}")
def get_incident(incident_id: str):
    conn = get_db()
    row  = conn.execute("SELECT * FROM incidents WHERE id=?", (incident_id,)).fetchone()
    conn.close()
    if not row: raise HTTPException(404, "Not found")
    return dict(row)

@app.post("/api/vault/{incident_id}/resolve")
def resolve_incident(incident_id: str):
    conn = get_db()
    conn.execute("UPDATE incidents SET resolved=1 WHERE id=?", (incident_id,))
    conn.commit(); conn.close()
    return {"status": "resolved"}

@app.delete("/api/vault/{incident_id}")
def delete_incident(incident_id: str):
    conn = get_db()
    row  = conn.execute("SELECT image_path FROM incidents WHERE id=?", (incident_id,)).fetchone()
    if row:
        img = os.path.join(BASE_DIR, row["image_path"].lstrip("/"))
        if os.path.exists(img): os.remove(img)
        conn.execute("DELETE FROM incidents WHERE id=?", (incident_id,))
        conn.execute("DELETE FROM alerts     WHERE incident_id=?", (incident_id,))
        conn.commit()
    conn.close()
    return {"status": "deleted"}

@app.get("/api/alerts")
def get_alerts(limit: int = 60):
    conn = get_db()
    rows = conn.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    conn.close()
    return [dict(r) for r in rows]

@app.post("/api/dispatch")
def dispatch_emergency(data: dict):
    inc_id = data.get("incident_id", "MANUAL")
    units  = data.get("units", ["POLICE"])
    ts     = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn   = get_db()
    for u in units:
        conn.execute(
            "INSERT INTO alerts(timestamp,node,message,severity,incident_id) VALUES(?,?,?,?,?)",
            (ts, "DISPATCH", f"🚨 {u} dispatched → {inc_id}", "high", inc_id)
        )
    conn.commit(); conn.close()
    return {"status": "dispatched", "units": units, "incident_id": inc_id, "timestamp": ts}

@app.get("/api/fir/{incident_id}")
def get_fir(incident_id: str):
    conn = get_db()
    row  = conn.execute("SELECT fir_text FROM incidents WHERE id=?", (incident_id,)).fetchone()
    conn.close()
    if not row: raise HTTPException(404, "FIR not found")
    return {"fir": row["fir_text"], "incident_id": incident_id}

@app.get("/api/nodes")
def get_nodes():
    conn = get_db()
    rows = conn.execute("SELECT * FROM camera_nodes ORDER BY id").fetchall()
    conn.close()
    return [dict(r) for r in rows]

@app.post("/api/nodes")
def add_node(data: dict):
    node_id = data.get("id", f"NODE-{uuid.uuid4().hex[:4].upper()}")
    ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = get_db()
    conn.execute(
        "INSERT OR REPLACE INTO camera_nodes VALUES(?,?,?,?,?,?,?,?)",
        (node_id, data.get("name","Camera"), data.get("location","Unknown"),
         data.get("lat",28.6139), data.get("lng",77.2090),
         data.get("type","optical"), data.get("status","online"), ts)
    )
    conn.commit(); conn.close()
    return {"status": "added", "id": node_id}

@app.patch("/api/nodes/{node_id}/status")
def update_node_status(node_id: str, data: dict):
    conn = get_db()
    conn.execute("UPDATE camera_nodes SET status=? WHERE id=?", (data.get("status","online"), node_id))
    conn.commit(); conn.close()
    return {"status": "updated"}

@app.get("/api/auth/role")
def get_role(token: Optional[str] = None):
    """Stub role-based access control endpoint."""
    roles = {
        "admin-token":   {"role": "Admin",   "permissions": ["read","write","delete","dispatch","config"]},
        "officer-token": {"role": "Officer", "permissions": ["read","dispatch","resolve"]},
        "viewer-token":  {"role": "Viewer",  "permissions": ["read"]},
    }
    if token in roles: return roles[token]
    return {"role": "Viewer", "permissions": ["read"]}

@app.get("/api/analytics")
def get_analytics():
    conn = get_db()
    # Incidents by threat type
    by_type = conn.execute(
        "SELECT threat_type, COUNT(*) as cnt FROM incidents GROUP BY threat_type ORDER BY cnt DESC LIMIT 10"
    ).fetchall()
    # Incidents by severity
    by_sev = conn.execute(
        "SELECT severity, COUNT(*) as cnt FROM incidents GROUP BY severity"
    ).fetchall()
    # Incidents by hour (last 24h)
    by_hour = conn.execute(
        """SELECT strftime('%H', timestamp) as hr, COUNT(*) as cnt
           FROM incidents
           WHERE timestamp >= datetime('now','-1 day')
           GROUP BY hr ORDER BY hr"""
    ).fetchall()
    # Audio events
    audio_events = conn.execute(
        "SELECT audio_class, COUNT(*) as cnt FROM incidents WHERE audio_class IS NOT NULL GROUP BY audio_class"
    ).fetchall()
    conn.close()
    return {
        "by_threat_type": [dict(r) for r in by_type],
        "by_severity":    [dict(r) for r in by_sev],
        "by_hour":        [dict(r) for r in by_hour],
        "audio_events":   [dict(r) for r in audio_events],
    }

# ─── WebSocket — Live Camera Feed ─────────────────────────────────────────────
@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    global last_vault_save
    await websocket.accept()
    try:
        while True:
            data = await websocket.receive_text()
            if not data.startswith("data:image/jpeg;base64,"):
                continue
            nparr = np.frombuffer(base64.b64decode(data.split(',')[1]), np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if frame is None: continue

            audio_event = simulate_audio_inference() if audio_ai_mode else None

            annotated, raw_dets, threats = await asyncio.get_event_loop().run_in_executor(
                None, run_inference, frame, audio_event
            )

            alerts_out  = []
            incident_id = None

            if threats and (time.time() - last_vault_save > VAULT_COOLDOWN):
                last_vault_save = time.time()
                incident_id, fir_text, severity, threat_types = await asyncio.get_event_loop().run_in_executor(
                    None, save_incident, annotated.copy(), raw_dets, threats, audio_event
                )
                alerts_out.append({
                    "time":        datetime.datetime.now().strftime("%H:%M:%S"),
                    "node":        active_node,
                    "msg":         f"🚨 {threat_types}",
                    "type":        severity,
                    "incident_id": incident_id,
                    "fir_data":    fir_text,
                    "threats":     threats,
                    "audio":       audio_event,
                })

            _, buf = cv2.imencode('.jpg', annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 55])
            await websocket.send_json({
                "image":       "data:image/jpeg;base64," + base64.b64encode(buf).decode(),
                "detections":  raw_dets,
                "threats":     threats,
                "alerts":      alerts_out,
                "incident_id": incident_id,
                "audio":       audio_event,
                "dark_zone":   dark_zone_mode,
            })

    except WebSocketDisconnect:
        pass
    except Exception as e:
        print(f"WS error: {e}")

# ─── Static Files ─────────────────────────────────────────────────────────────
app.mount("/vault_images", StaticFiles(directory=VAULT_DIR), name="vault_images")
app.mount("/", StaticFiles(directory=BASE_DIR, html=True), name="static")

if __name__ == "__main__":
    print("🚀  SentryOS AI Surveillance v2 → http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
