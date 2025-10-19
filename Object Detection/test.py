import cv2
import time

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Error: Camera not found!")
    exit()

time.sleep(2)  # Wait 2 seconds before processing

success, img = cap.read()
if success:
    cv2.imshow("Test Window", img)
    cv2.waitKey(5000)  # Keep window open for 5 seconds

cap.release()
cv2.destroyAllWindows()
