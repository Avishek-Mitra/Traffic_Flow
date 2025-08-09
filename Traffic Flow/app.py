import cv2
import pandas as pd
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from collections import Counter

# Load YOLOv8 model
model = YOLO("yolov8n.pt")  # Use yolov8s.pt or higher for better accuracy

# Initialize DeepSORT tracker
tracker = DeepSort(max_age=30)

# Open video
cap = cv2.VideoCapture("traffic_video.mp4")
frame_count = 0
vehicle_log = dict()

# Get frame dimensions
ret, test_frame = cap.read()
h, w, _ = test_frame.shape
lane1_x = int(w * 1/3)
lane2_x = int(w * 2/3)
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

def draw_lanes(frame):
    cv2.line(frame, (lane1_x, 0), (lane1_x, h), (0, 255, 0), 2)
    cv2.line(frame, (lane2_x, 0), (lane2_x, h), (0, 255, 0), 2)
    return frame

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = draw_lanes(frame)
    results = model(frame)[0]
    detections = results.boxes.data.cpu().numpy()
    detections_for_tracker = []

    for *xyxy, conf, cls in detections:
        if int(cls) in [2, 3, 5, 7]:  # Car, Motorcycle, Bus, Truck
            x1, y1, x2, y2 = map(int, xyxy)
            w_box, h_box = x2 - x1, y2 - y1
            detections_for_tracker.append(([x1, y1, w_box, h_box], conf, "vehicle"))

    tracks = tracker.update_tracks(detections_for_tracker, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue
        track_id = track.track_id
        ltrb = track.to_ltrb()
        x_center = int((ltrb[0] + ltrb[2]) / 2)

        if x_center < lane1_x:
            lane = 1
        elif x_center < lane2_x:
            lane = 2
        else:
            lane = 3

        if track_id not in vehicle_log:
            vehicle_log[track_id] = {
                'lane': lane,
                'frame': frame_count,
                'time': round(cap.get(cv2.CAP_PROP_POS_MSEC) / 1000, 2)
            }

        # Draw bounding box and label
        cv2.rectangle(frame, (int(ltrb[0]), int(ltrb[1])), (int(ltrb[2]), int(ltrb[3])), (255, 0, 0), 2)
        cv2.putText(frame, f"ID:{track_id} Lane:{lane}", (int(ltrb[0]), int(ltrb[1]) - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    frame_count += 1
    cv2.imshow("Traffic Flow Analysis", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()

# Export vehicle log to CSV
df = pd.DataFrame([
    {'Vehicle ID': vid, 'Lane': data['lane'], 'Frame': data['frame'], 'Time': data['time']}
    for vid, data in vehicle_log.items()
])
df.to_csv("vehicle_output.csv", index=False)

# Print summary
summary = Counter([data['lane'] for data in vehicle_log.values()])
print("\nVehicle Count per Lane:")
for lane in sorted(summary):
    print(f"Lane {lane}: {summary[lane]} vehicles")
