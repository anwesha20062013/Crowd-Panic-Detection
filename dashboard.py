import streamlit as st
import cv2
import math
import tempfile
import os
import pandas as pd
from ultralytics import YOLO


# Page settings
st.set_page_config(
    page_title="Crowd Panic Detection",
    page_icon="🚨",
    layout="wide"
)


st.title("🚨 Crowd Panic Detection System")

st.write(
    "AI system using YOLOv8 + Computer Vision to detect crowd risk levels"
)


# Load model
model = YOLO("yolov8n.pt")
previous_positions = {}
history = []

uploaded_video = st.file_uploader(
    "Upload CCTV Video",
    type=["mp4"]
)


if uploaded_video:

    temp_file = tempfile.NamedTemporaryFile(delete=False)

    temp_file.write(uploaded_video.read())


    st.video(temp_file.name)


    if st.button("Analyze Crowd"):


        cap = cv2.VideoCapture(temp_file.name)


        frame_area = st.empty()

        col1, col2, col3 = st.columns(3)

        people_card = col1.empty()
        speed_card = col2.empty()
        risk_card = col3.empty()
        risk_meter = st.empty()
        
        st.subheader("📊 Crowd Activity Trend")
        chart_area = st.empty()
        while True:

            ret, frame = cap.read()

            if not ret:
                break


            results = model(frame)

            people = 0
            total_speed = 0
            movement_count = 0


            for r in results:

                for box in r.boxes:

                    if int(box.cls[0]) == 0:

                        people += 1
                        x1, y1, x2, y2 = map(
                         int,
                         box.xyxy[0]
                        )

                        center_x = (x1+x2)//2
                        center_y = (y1+y2)//2

                        person_id = people


                        if person_id in previous_positions:

                          old_x, old_y = previous_positions[person_id]

                          speed = math.sqrt(
                            (center_x-old_x)**2 +
                            (center_y-old_y)**2
                          )

                          total_speed += speed
                          movement_count += 1


                        previous_positions[person_id] = (
                           center_x,
                           center_y
                        )

            if movement_count > 0:
             avg_speed = total_speed / movement_count

            else:
             avg_speed = 0

            if people > 15 and avg_speed > 25:

               status = "🚨 PANIC ALERT"
               risk = 90


            elif people > 10:

             status = "⚠️ CROWDED"
             risk = 60


            else:

             status = "✅ SAFE"
             risk = 20


            people_card.metric(
             "👥 People Count",
              people
            )

            speed_card.metric(
             "🏃 Movement Speed",
            int(avg_speed) 
            )

            risk_card.metric(
              "⚠️ Risk Level",
               status
            )
            risk_meter.progress(
                risk
            )
            history.append(
               {
                "People Count": people,
                "Movement Speed": avg_speed
               }
            )

            chart_data = pd.DataFrame(history)
            chart_area.line_chart(chart_data)

            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            frame_area.image(
                frame
            )


        cap.release()