import cv2
import easyocr

# Load scoreboard screenshot
image = cv2.imread("screenshots/scoreboard1.png")

if image is None:
    raise FileNotFoundError("Scoreboard image not found.")

# Initialize the OCR reader
reader = easyocr.Reader(['en'], gpu=False)

# Detect text inside the image
results = reader.readtext(image)

# Display extracted text and confidence
for box, text, confidence in results:
    print(f"{text} | Confidence: {confidence:.2f}")
