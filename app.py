from ultralytics import YOLO
import cv2
import math

previous_positions = {}

# Load YOLO
model = YOLO("yolov8n.pt")

# Video
video_path = "videos/crowd.mp4"
cap = cv2.VideoCapture(video_path)
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

out = cv2.VideoWriter(
    "output/result.mp4",
    fourcc,
    20.0,
    (
        int(cap.get(3)),
        int(cap.get(4))
    )
)


while True:

    ret, frame = cap.read()

    if not ret:
        break


    results = model.track(
      frame,
      persist=True,
      tracker="bytetrack.yaml"
    )

    people_count = 0
    total_speed = 0
    movement_count = 0


    for result in results:

        for box in result.boxes:

            cls = int(box.cls[0])


            # person detection
            if cls == 0:

                people_count += 1


                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0]
                )
                center_x = (x1+x2)//2
                center_y = (y1+y2)//2

                if box.id is None:
                 continue

                person_id = int(box.id[0])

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


                cv2.rectangle(
                    frame,
                    (x1,y1),
                    (x2,y2),
                    (0,255,0),
                    2
                )


    # =====================
    # Crowd Density Logic
    # =====================

    if movement_count > 0:
      avg_speed = total_speed / movement_count

    else:
      avg_speed = 0


    if people_count > 15 and avg_speed > 25:

      status = "PANIC ALERT"

    elif people_count > 10:

      status = "CROWDED"

    else:

      status = "SAFE"


    # show count
    cv2.putText(
        frame,
        f"People Count: {people_count}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )
    cv2.putText(
      frame,
      f"Movement Speed: {int(avg_speed)}",
      (20,140),
      cv2.FONT_HERSHEY_SIMPLEX,
      1,
      (255,0,0),
      2
    )


    # show status
    cv2.putText(
        frame,
        f"Status: {status}",
        (20,90),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,0,255),
        2
    )

    out.write(frame)
    cv2.imshow(
        "Crowd Panic Detection",
        frame
    )


    if cv2.waitKey(1) == ord("q"):
        break



cap.release()

out.release()

cv2.destroyAllWindows()