# Satya-CC3H-206-
## SentryOS - AI Surveillance Command Center

### Description
SentryOS is an advanced, AI-powered smart surveillance and emergency response system. By leveraging YOLOv8 object detection via COCO classes, it continuously monitors high-priority optical and thermal camera nodes to identify critical anomalies and threats.

Key Features:
- **Crime & Accident Detection**: Recognizes vehicle collisions, weapon threats (knives, baseball bats, scissors), physical assaults, and fallen persons based on proximity bounds and object interaction logic.
- **Auto-FIR Generator**: Once a threat is confirmed, the system immediately locks the instance, records the evidence frame, and generates an automated Law Enforcement First Information Report (FIR).
- **Emergency Dispatch Network**: Native integration for immediate dispatch logic of local Police, Ambulance, Fire Brigade, and Women Helplines.
- **Audio Intelligence (Simulated)**: A baseline for sound-based detections like glass breaking, gunshots, screams, to corroborate visual anomalies.
- **Dark Zone mode**: Simulates IR/thermal enhancements to penetrate poor visibility environments alongside conventional feeds.

### Setup Guide

**1. Prerequisites**
- Python 3.9+
- A working webcam/video feed input for stream ingestion.

**2. Installation**

Step 1. Clone the codebase and navigate to the directory:
```bash
git clone https://github.com/CodeCrafter3-0-2/Satya-CC3H-206-.git
cd Satya-CC3H-206-
```

Step 2. Install the necessary pip packages:
```bash
pip3 install fastapi uvicorn "numpy<2" "opencv-python<4.9" "opencv-python-headless<4.9" ultralytics
```

Step 3. Prepare the AI Models Directory:
```bash
python3 -c "import os; from ultralytics import YOLO; os.makedirs('models', exist_ok=True); m = YOLO('yolov8n.pt'); m.save('models/yolov8n.pt')"
```

**3. Execution**

Launch the local SentryOS AI Backend server:
```bash
python3 main.py
```

The system will start and be accessible at: `http://127.0.0.1:8000`.
Open the dashboard, navigate to the **Live Stream** pane, and authorize camera access to initialize the multi-node YOLOv8 inferences!
