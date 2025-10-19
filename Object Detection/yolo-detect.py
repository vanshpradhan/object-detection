from ultralytics import YOLO
import cv2

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Cannot open webcam!")
    exit()

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Error: Failed to capture frame")
        break

    # Run YOLO object detection
    results = model(frame)

    # Draw bounding boxes and labels
    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = box.conf[0].item()
            cls = int(box.cls[0].item())
            label = f"{model.names[cls]} {conf:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Display output
    cv2.imshow("YOLOv8 Object Detection", frame)

    # Handle closing of window properly
    key = cv2.waitKey(1) & 0xFF  
    if key == 27:  # ESC key pressed
        break
    if cv2.getWindowProperty("YOLOv8 Object Detection", cv2.WND_PROP_VISIBLE) < 1:  
        break  # X button clicked

# Release resources
cap.release()
cv2.destroyAllWindows()
