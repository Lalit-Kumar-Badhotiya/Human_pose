import cv2
import mediapipe as mp
import os

def process_video(input_path, output_folder):
    # Initialize MediaPipe Pose
    mp_drawing = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose

    # Check if input file exists
    if not os.path.exists(input_path):
        print("###################Input video not found:", input_path)
        return

    # Create output folder if not exists
    os.makedirs(output_folder, exist_ok=True)

    # Get video name and create output path
    video_name = os.path.basename(input_path)
    output_path = os.path.join(output_folder, f"pose_{video_name}")

    # Open the input video
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print("#################Could not open video:", input_path)
        return

    # Get video details
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')

    # Create VideoWriter for output
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    processed_frames = 0

    print(f"######################Processing started for {video_name}...##############")
    with mp_pose.Pose(static_image_mode=False, min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                break

            # Convert color (OpenCV uses BGR, MediaPipe uses RGB)
            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = pose.process(image)

            # Draw pose landmarks on frame
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(
                    image,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
                )

            out.write(image)
            processed_frames += 1
            progress = int((processed_frames / total_frames) * 100)
            print(f"Progress: {progress}%")

    cap.release()
    out.release()
    print(f"###########################Processing complete! Saved output to: {output_path}##############")

def process_image(input_path, output_folder):
    # Initialize MediaPipe Pose
    mp_drawing = mp.solutions.drawing_utils
    mp_pose = mp.solutions.pose

    # Check if input file exists
    if not os.path.exists(input_path):
        print("###################Input image not found:", input_path)
        return

    # Create output folder if not exists
    os.makedirs(output_folder, exist_ok=True)

    # Get image name and create output path
    image_name = os.path.basename(input_path)
    output_path = os.path.join(output_folder, f"pose_{image_name}")

    print(f"######################Processing started for {image_name}...##############")
    with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
        image = cv2.imread(input_path)
        # Convert color (OpenCV uses BGR, MediaPipe uses RGB)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = pose.process(image_rgb)

        # Draw pose landmarks on frame
        image.flags.writeable = True
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                image,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                connection_drawing_spec=mp_drawing.DrawingSpec(color=(0, 0, 255), thickness=2)
            )
        cv2.imwrite(output_path, image)

    print(f"###########################Processing complete! Saved output to: {output_path}##############")

# Example usage
if __name__ == "__main__":
    import sys
    if len(sys.argv) != 3:
        print("Usage: python pose.py <input_path> <output_folder>")
    else:
        input_path = sys.argv[1]
        output_directory = sys.argv[2]
        if input_path.lower().endswith(('.png', '.jpg', '.jpeg')):
            process_image(input_path, output_directory)
        else:
            process_video(input_path, output_directory)
