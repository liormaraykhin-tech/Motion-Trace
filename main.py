
import cv2
import math
import matplotlib.pyplot as plt
import numpy as np


def analyze_video(video_path):
    # Open the selected video
    capture = cv2.VideoCapture(video_path)

    if not capture.isOpened():
        print("Error: Could not open video")
        return

    # Read the first frame of the video
    success, frame = capture.read()

    if not success:
        print("Error: Could not read video frame")
        capture.release()
        return

    if success:
        # Let the user select the object to track (Region of Interest)
        cv2.namedWindow("Select pendulum", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Select pendulum", 900, 600)

        x, y, w, h = cv2.selectROI("Select pendulum", frame)

        if w == 0 or h == 0:
            capture.release()
            cv2.destroyAllWindows()
            return

        # Extract the selected region to use as a tracking template
        template = frame[y:y+h, x:x+w]

        cv2.waitKey(0)
        cv2.destroyAllWindows()

        seek_success = capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        success, later_frame = capture.read()

        # Find the selected object in the first frame
        result = cv2.matchTemplate(
            later_frame, template, cv2.TM_CCOEFF_NORMED
        )

        # Store matching confidence scores for each frame
        match_scores = []

        min_value, max_value, min_location, max_location = cv2.minMaxLoc(result)
        match_scores.append(max_value)

        top_left = max_location
        bottom_right = (top_left[0] + w, top_left[1] + h)

        cv2.rectangle(later_frame, top_left, bottom_right, (0, 0, 255), 2)

        frame1 = np.zeros(
            shape=(frame.shape[0], frame.shape[1], 3),
            dtype=np.uint8
        )

        display_frame = cv2.add(later_frame, frame1)

        cv2.namedWindow("Selected object", cv2.WINDOW_NORMAL)
        cv2.imshow("Selected object", display_frame)
        cv2.resizeWindow("Selected object", 900, 600)
        cv2.waitKey(0)

        success, later_frame = capture.read()

        # Store the object's center position and corresponding frame number
        centers = [(top_left[0] + w // 2, top_left[1] + h // 2)]
        center_frame_numbers = [0]

        # Track the object throughout the remaining video frames
        frame_number = 1

        while success == True:
            # Limit the search to an area around the previous object position
            search_area = later_frame[
                max(0, top_left[1] - 150):min(
                    later_frame.shape[0], top_left[1] + h + 150
                ),
                max(0, top_left[0] - 150):min(
                    later_frame.shape[1], top_left[0] + w + 150
                )
            ]

            if search_area.shape[0] < h or search_area.shape[1] < w:
                break

            # Find the best match in the current search area
            result = cv2.matchTemplate(
                search_area, template, cv2.TM_CCOEFF_NORMED
            )

            min_value, max_value, min_location, max_location = cv2.minMaxLoc(result)

            candidate_top_left = (
                max(0, top_left[0] - 150) + max_location[0],
                max(0, top_left[1] - 150) + max_location[1]
            )

            match_scores.append(max_value)

            # Display a warning when the matching confidence is too low
            if max_value < 0.5:
                cv2.putText(
                    later_frame,
                    f"Low match: {max_value:.2f}",
                    (20, 60),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            if max_value >= 0.5:
                top_left = candidate_top_left

                centers.append((
                    top_left[0] + w // 2,
                    top_left[1] + h // 2
                ))

                center_frame_numbers.append(frame_number)

                # Draw the object's movement path
                cv2.line(frame1, centers[-1], centers[-2], (0, 0, 255), 2)
                cv2.circle(frame1, centers[-1], 5, (0, 0, 255), -1)

            frame_number += 1
            bottom_right = (top_left[0] + w, top_left[1] + h)

            cv2.putText(
                later_frame,
                f"Match: {max_value:.2f}",
                (20, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.rectangle(later_frame, top_left, bottom_right, (0, 0, 255), 2)

            display_frame = cv2.add(later_frame, frame1)

            cv2.imshow("Selected object", display_frame)
            cv2.waitKey(30)

            success, later_frame = capture.read()

        fps = capture.get(cv2.CAP_PROP_FPS)

        if fps <= 0:
            print("Error: Invalid video FPS")
            capture.release()
            return

        # Convert tracked positions into time-based data
        position_times = []
        y_positions = []
        x_positions = []

        for index in range(0, len(centers)):
            position_times.append(center_frame_numbers[index] / fps)
            y_positions.append(centers[index][1])
            x_positions.append(centers[index][0])

        # Calculate the object's total speed between detected positions
        speeds = []

        for index in range(1, len(centers)):
            dx = centers[index][0] - centers[index - 1][0]
            dy = centers[index][1] - centers[index - 1][1]

            distance = math.sqrt(dx * dx + dy * dy)

            delta_frames = (
                center_frame_numbers[index] - center_frame_numbers[index - 1]
            )
            delta_time = delta_frames / fps

            speeds.append(distance / delta_time)

        # Calculate horizontal and vertical velocity components
        x_velocities = []
        y_velocities = []

        for index in range(1, len(centers)):
            delta_frames = (
                center_frame_numbers[index] - center_frame_numbers[index - 1]
            )
            delta_time = delta_frames / fps

            x_velocities.append(
                (x_positions[index] - x_positions[index - 1]) / delta_time
            )
            y_velocities.append(
                (y_positions[index] - y_positions[index - 1]) / delta_time
            )

        # Smooth velocity data using a moving average
        smoothed_x_velocities = []
        smoothed_y_velocities = []

        for index in range(2, len(x_velocities) - 2):
            window1 = x_velocities[index - 2:index + 3]
            window_avg1 = sum(window1) / len(window1)
            smoothed_x_velocities.append(window_avg1)

            window2 = y_velocities[index - 2:index + 3]
            window_avg2 = sum(window2) / len(window2)
            smoothed_y_velocities.append(window_avg2)

        smoothed_speeds = []

        for index in range(2, len(speeds) - 2):
            window = speeds[index - 2:index + 3]
            window_avg = sum(window) / len(window)
            smoothed_speeds.append(window_avg)

        times = []
        match_times = []

        for index in range(len(match_scores)):
            match_times.append(index / fps)

        for index in range(1, len(centers)):
            times.append(center_frame_numbers[index] / fps)

        smoothed_times = times[2:-2]

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        # Graph 1 - Speed
        axes[0, 0].plot(times, speeds, label="Raw speed", alpha=0.5)
        axes[0, 0].plot(
            smoothed_times,
            smoothed_speeds,
            label="Smoothed speed",
            color="orange"
        )

        axes[0, 0].set_title("Pendulum speed over time")
        axes[0, 0].set_xlabel("Time (seconds)")
        axes[0, 0].set_ylabel("Speed (pixels per second)")
        axes[0, 0].grid(True)
        axes[0, 0].legend()

        # Graph 2 - Template matching score
        axes[0, 1].plot(match_times, match_scores)
        axes[0, 1].set_title("Template matching score over time")
        axes[0, 1].set_xlabel("Time (seconds)")
        axes[0, 1].set_ylabel("Match score (-1 to 1)")
        axes[0, 1].grid(True)

        # Graph 3 - Vertical position
        axes[1, 0].plot(position_times, y_positions)
        axes[1, 0].set_title("Pendulum vertical position over time")
        axes[1, 0].set_xlabel("Time (seconds)")
        axes[1, 0].set_ylabel("Y Position (pixels)")
        axes[1, 0].grid(True)

        # Graph 4 - Horizontal position
        axes[1, 1].plot(position_times, x_positions)
        axes[1, 1].set_title("Pendulum horizontal position over time")
        axes[1, 1].set_xlabel("Time (seconds)")
        axes[1, 1].set_ylabel("X Position (pixels)")
        axes[1, 1].grid(True)

        plt.tight_layout()
        plt.show()

        plt.figure(figsize=(10, 5))

        plt.plot(times, x_velocities, label="X velocity", alpha=0.5)
        plt.plot(times, y_velocities, label="Y velocity", color="orange")
        plt.plot(
            smoothed_times,
            smoothed_x_velocities,
            label="X smoothed velocity",
            alpha=0.8
        )
        plt.plot(
            smoothed_times,
            smoothed_y_velocities,
            label="Y smoothed velocity",
            color="yellow"
        )

        plt.title("Pendulum velocity components over time")
        plt.xlabel("Time (seconds)")
        plt.ylabel("Velocity (pixels per second)")
        plt.legend()
        plt.grid(True)
        plt.show()

        # Detect local maximum points in the horizontal motion
        maxima_indices = []

        for index in range(1, len(x_positions) - 1):
            if (
                x_positions[index] > x_positions[index + 1]
                and x_positions[index] > x_positions[index - 1]
            ):
                maxima_indices.append(index)

        plt.figure(figsize=(10, 5))
        plt.plot(position_times, x_positions)

        plt.scatter(
            [position_times[i] for i in maxima_indices],
            [x_positions[i] for i in maxima_indices],
            color="red"
        )

        plt.grid(True)
        plt.show()

        capture.release()
        cv2.destroyAllWindows()
