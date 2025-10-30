import cv2
import os
from ultralytics import YOLO

def process_video(input_path, output_path):
    # Load YOLOv8 pose model
    model = YOLO("yolov8n-pose.pt")  # lightweight pose model

    print(f"############Processing of video started for################ {input_path}...")

    cap = cv2.VideoCapture(input_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    processed_frames = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Run pose detection
        results = model.predict(source=frame, stream=False, verbose=False)
        annotated_frame = results[0].plot()  # draw skeletons on frame

        out.write(annotated_frame)
        processed_frames += 1
        progress = int((processed_frames / total_frames) * 100)
        print(f"Progress: {progress}%")

    cap.release()
    out.release()
    print(f"###############Completed: {input_path} → saved to {output_path}##################")

def process_image(input_path, output_path):
    # Load YOLOv8 pose model
    model = YOLO("yolov8n-pose.pt")  # lightweight pose model

    print(f"############Processing of image started for################ {input_path}...")

    frame = cv2.imread(input_path)

    # Run pose detection
    results = model.predict(source=frame, stream=False, verbose=False)
    annotated_frame = results[0].plot()  # draw skeletons on frame

    cv2.imwrite(output_path, annotated_frame)
    print(f"###############Completed: {input_path} → saved to {output_path}##################")

if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python yolo.py <input_path> <output_path>")
    else:
        input_path = sys.argv[1]
        output_path = sys.argv[2]
        if input_path.lower().endswith(('.png', '.jpg', '.jpeg')):
            process_image(input_path, output_path)
        else:
            process_video(input_path, output_path)
