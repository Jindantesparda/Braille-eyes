import cv2
import torch
import time
import numpy as np
import openal

# Initialize OpenAL
openal.oalInit()

# Load a MiDaS model for depth estimation

#model_type = "DPT_Large"     # MiDaS v3 - Large     (highest accuracy, slowest inference speed)
#model_type = "DPT_Hybrid"   # MiDaS v3 - Hybrid    (medium accuracy, medium inference speed)
model_type = "MiDaS_small" #for the slow pcs (lowest accuracy, fastest inference speed)
midas = torch.hub.load("intel-isl/MiDaS", model_type)

# Move model to GPU if available
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
midas.to(device)
midas.eval()

# Load transforms to resize and normalize the image
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")

if model_type == "DPT_Large" or model_type == "DPT_Hybrid":
    transform = midas_transforms.dpt_transform
else:
    transform = midas_transforms.small_transform

# Open up the video capture from a webcam
cap = cv2.VideoCapture(0)

# Reduce the resolution of the input frames to speed up processing
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# Create an OpenAL audio source
source = openal.oalOpen("noise-only.wav")
source.set_position([0, 0, 0])  # Initial position at the center
source.play()

while cap.isOpened():
    success, img = cap.read()
    if not success:
        break

    start = time.time()

    img_copy = img.copy()

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Apply input transforms
    input_batch = transform(img).to(device)

    # Prediction and resize to original resolution
    with torch.no_grad():
        prediction = midas(input_batch)
        prediction = torch.nn.functional.interpolate(
            prediction.unsqueeze(1),
            size=img.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth_map = prediction.cpu().numpy()
    depth_map = cv2.normalize(depth_map, None, 0, 1, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_64F)

    end = time.time()
    totalTime = end - start
    fps = 1 / totalTime

    # Convert depth map to 8-bit for visualization
    depth_map_vis = (depth_map * 255).astype(np.uint8)

    # Threshold to find the closest objects (lighter areas)
    _, thresh = cv2.threshold(depth_map_vis, 200, 255, cv2.THRESH_BINARY)

    # Find contours of the closest objects
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Find the largest contour (assuming it's the closest object)
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(largest_contour)

        # Calculate the center of the object
        center_x = x + w // 2
        center_y = y + h // 2

        # Adjust audio source position based on the center coordinates
        # Normalize the coordinates to be within a certain range
        source_pos = [2 * (center_x / img.shape[1] - 0.5), 0, 2 * (0.5 - center_y / img.shape[0])]
        source.set_position(source_pos)

        # Draw bounding box around the closest object
        cv2.rectangle(img_copy, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.rectangle(depth_map_vis, (x, y), (x + w, y + h), (0, 255, 0), 2)

    # Display the results
    img_copy = cv2.cvtColor(img_copy, cv2.COLOR_RGB2BGR)
    cv2.putText(img_copy, f'FPS: {int(fps)}', (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 2)
    cv2.imshow('Image', img_copy)
    cv2.imshow('Depth Map', depth_map_vis)

    if cv2.waitKey(5) & 0xFF == 27:
        break

# Stop and close the audio source
source.stop()
source.close()

# Clean up
openal.oalQuit()
cap.release()
cv2.destroyAllWindows()