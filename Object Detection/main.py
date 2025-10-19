import cv2
import time

thres = 0.45  # Detection threshold

# Initialize webcam
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Camera not found!")
    exit()

print("Camera Opened Successfully!")

cap.set(3, 1280)  # Width
cap.set(4, 720)   # Height
cap.set(10, 150)  # Brightness

# Load class names
classNames = []
classFile = 'coco.names'

try:
    with open(classFile, 'rt') as f:
        classNames = f.read().strip().split('\n')
except FileNotFoundError:
    print(f"Error: '{classFile}' not found!")
    exit()

# Load model
configPath = 'ssd_mobilenet_v3_large_coco_2020_01_14.pbtxt'
weightsPath = 'frozen_inference_graph.pb'

if not (cv2.os.path.exists(configPath) and cv2.os.path.exists(weightsPath)):
    print("Error: Model files not found!")
    exit()

net = cv2.dnn_DetectionModel(weightsPath, configPath)
net.setInputSize(320, 320)  
net.setInputScale(1.0 / 127.5)
net.setInputMean((127.5, 127.5, 127.5))
net.setInputSwapRB(True)

print("Model Loaded Successfully!")

time.sleep(2)  # Ensure camera is ready before processing

while cap.isOpened():
    success, img = cap.read()

    if not success:
        print("Error: Camera frame not captured!")
        break  # Stop if the camera fails

    print("Frame Captured Successfully!")

    classIds, confs, bbox = net.detect(img, confThreshold=thres)

    if len(classIds) != 0:
        for classId, confidence, box in zip(classIds.flatten(), confs.flatten(), bbox):
            cv2.rectangle(img, box, color=(0, 255, 0), thickness=2)
            label = classNames[classId - 1].upper() if 0 < classId <= len(classNames) else "UNKNOWN"
            cv2.putText(img, f"{label} {round(confidence * 100, 2)}%", 
                        (box[0] + 10, box[1] + 30), cv2.FONT_HERSHEY_COMPLEX, 0.8, (0, 255, 0), 2)

    # Show output
    cv2.imshow('Output', img)

    # Exit if ESC key is pressed
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC key
        print("ESC Key Pressed. Exiting...")
        break

    # Check if window is manually closed
    if cv2.getWindowProperty('Output', cv2.WND_PROP_VISIBLE) < 1:
        print("Window Closed. Exiting...")
        break

cap.release()
cv2.destroyAllWindows()
cv2.waitKey(1)  # Ensures the window fully closes
print("Program Exited Successfully!")
