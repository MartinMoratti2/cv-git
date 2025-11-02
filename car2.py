import cv2
import numpy as np
import pytesseract

# Path to Tesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Load and preprocess 
img = cv2.imread('car2.jpg')
img = cv2.resize(img, (620, 480))
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
gray = cv2.equalizeHist(gray)
gray = cv2.bilateralFilter(gray, 11, 75, 75)

# Bottom half 
h, w = gray.shape
bottom_half = gray[int(h * 0.55):, :]

# Edge detection
edges = cv2.Canny(bottom_half, 80, 200)
contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contours = sorted(contours, key=cv2.contourArea, reverse=True)

plate_img = None
for c in contours[:10]:
    x, y, w_c, h_c = cv2.boundingRect(c)
    ratio = w_c / float(h_c)
    if 2 < ratio < 8 and 20 < h_c < 120:
        y_abs = int(h * 0.55) + y

        # Fine-tuned crop (higher + more left)
        pad_y_up, pad_y_down = 10, 5
        pad_x_left, pad_x_right = 20, 10

        y1 = max(0, y_abs - pad_y_up)
        y2 = min(h, y_abs + h_c + pad_y_down)
        x1 = max(0, x - pad_x_left)
        x2 = min(img.shape[1], x + w_c + pad_x_right)

        plate_img = gray[y1:y2, x1:x2]
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 3)
        break

# OCR phase
if plate_img is not None:
    plate_img = cv2.resize(plate_img, None, fx=3, fy=3)
    plate_img = cv2.GaussianBlur(plate_img, (5, 5), 0)

    # CLAHE for lighting correction
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    plate_img = clahe.apply(plate_img)

    # Adaptive threshold
    plate_img = cv2.adaptiveThreshold(plate_img, 255,
                                      cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                      cv2.THRESH_BINARY, 51, 8)

    # Invert if necessary
    mean_intensity = np.mean(plate_img)
    if mean_intensity < 128:
        plate_img = cv2.bitwise_not(plate_img)

    # Clean edges
    kernel = np.ones((2, 2), np.uint8)
    plate_img = cv2.morphologyEx(plate_img, cv2.MORPH_OPEN, kernel)

    # OCR config
    config = r'--oem 3 --psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'
    text = pytesseract.image_to_string(plate_img, config=config)
    print("Detected plate text:", text.strip())

    cv2.imshow("Detected Plate", img)
    cv2.imshow("Cropped Plate", plate_img)
else:
    print("No valid plate detected.")

cv2.waitKey(0)
cv2.destroyAllWindows()
