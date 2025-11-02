import cv2

# load face detection model
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# Open cam
cap = cv2.VideoCapture(0)

while True:
    # Read frame
    ret, img = cap.read()
    if not ret:
        break

    # Convert gray scale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # faces detection
    faces = face_cascade.detectMultiScale(gray, 1.1, 4)

    # Rectangle and coord
    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(img, f"X:{x} Y:{y}", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    # display video flow
    cv2.imshow('Face Detection - Press Q to Quit', img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
