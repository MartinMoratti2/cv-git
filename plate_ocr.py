import cv2
import easyocr
import os

# Create OCR reader (English)
reader = easyocr.Reader(['en'])

# List of images to process
car_images = ['car1.jpg', 'car2.jpg', 'car3.jpg', 'car4.jpg']

# Loop through each image
for img_name in car_images:
    if not os.path.exists(img_name):
        print(f"Image '{img_name}' not found.")
        continue

    print(f"\nProcessing image: {img_name}")

    # Read and resize image
    img = cv2.imread(img_name)
    img = cv2.resize(img, (800, 600))

    # Convert to grayscale and reduce noise
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 11, 17, 17)
    gray = cv2.equalizeHist(gray)

    # OCR detection
    results = reader.readtext(gray)

    if len(results) == 0:
        print("No plate detected automatically.")
        continue

    print("\n--- OCR Results ---")

    # Draw results
    for (bbox, text, prob) in results:
        (top_left, top_right, bottom_right, bottom_left) = bbox
        top_left = tuple(map(int, top_left))
        bottom_right = tuple(map(int, bottom_right))

        # Draw bounding box
        cv2.rectangle(img, top_left, bottom_right, (0, 255, 0), 2)

        # Display recognized text and confidence
        cv2.putText(
            img, f"{text} ({prob:.2f})",
            (top_left[0], top_left[1] - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8,
            (255, 0, 0), 2
        )

        print(f"{text} ({prob:.2f})")

    # Show and save result
    cv2.imshow("Detected Plate", img)
    output_name = f"result_{img_name}"
    cv2.imwrite(output_name, img)
    print(f"Saved as '{output_name}'")

    cv2.waitKey(0)
    cv2.destroyAllWindows()

print("\nProcessing complete for all images.")
