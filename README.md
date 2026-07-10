# 🚨 AI Crowd Panic Detection System

A Computer Vision project that detects crowd density and panic situations from CCTV videos using YOLOv8 and movement analysis.


## 📌 Features

- Real-time human detection
- Crowd counting
- Movement speed analysis
- Panic risk prediction
- SAFE / CROWDED / PANIC ALERT classification
- Interactive Streamlit dashboard
- Live crowd activity graph


## 🛠 Technologies Used

- Python
- YOLOv8
- OpenCV
- Streamlit
- Pandas
- Computer Vision


## 🧠 Project Workflow

CCTV Video
        ↓
YOLOv8 Detection
        ↓
Person Tracking
        ↓
Movement Analysis
        ↓
Risk Prediction
        ↓
Dashboard Visualization


## 📊 Output

Risk Levels:

✅ SAFE

⚠️ CROWDED

🚨 PANIC ALERT


## 🚀 How to Run

Install dependencies:

pip install -r requirements.txt


Run dashboard:

streamlit run dashboard.py


## Future Improvements

- Real CCTV integration
- Alert notifications
- Advanced action recognition model