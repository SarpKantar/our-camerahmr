import os
import cv2
import argparse
from glob import glob

from mesh_estimator import HumanMeshEstimator


def make_parser():
    parser = argparse.ArgumentParser(description='CameraHMR Video Regressor')
    parser.add_argument("--video_folder", type=str, default="input_videos",
                        help="Path to input video folder.")
    parser.add_argument("--output_folder", type=str, required=True,
                        help="Path to output folder. Outputs will be organized per video.")
    parser.add_argument("--frame_ext", type=str, default=".jpg",
                        help="Temporary image extension for extracted frames.")
    parser.add_argument("--make_side_by_side", action="store_true",
                        help="If set, also creates a side-by-side video combining input and output.")
    return parser


def extract_and_process_video(video_path, estimator, output_root, temp_root, frame_ext, make_side_by_side=False):
    video_basename = os.path.splitext(os.path.basename(video_path))[0]

    video_output_folder = os.path.join(output_root, video_basename)
    os.makedirs(video_output_folder, exist_ok=True)

    temp_frames_folder = os.path.join(temp_root, video_basename)
    os.makedirs(temp_frames_folder, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[WARN] Failed to open video: {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"[INFO] Processing '{os.path.basename(video_path)}' at {fps:.2f} FPS with {total_frames} frames...")

    # Prepare video writers (initialized lazily when first overlay is available)
    overlay_video_path = os.path.join(video_output_folder, f"{video_basename}_output.mp4")
    combined_video_path = os.path.join(video_output_folder, f"{video_basename}_combined.mp4")
    overlay_writer = None
    combined_writer = None

    frame_index = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_filename = os.path.join(
            temp_frames_folder, f"{video_basename}_{frame_index:06d}{frame_ext}"
        )
        # Save frame temporarily so we can reuse the image-processing pipeline
        ok = cv2.imwrite(frame_filename, frame)
        if not ok:
            print(f"[WARN] Could not write frame {frame_index} for video {video_basename}")
            frame_index += 1
            continue

        # Process the saved frame and write results into the per-video output folder
        estimator.process_image(frame_filename, video_output_folder, frame_index)

        # After processing, locate the produced overlay image and write it to the output video(s)
        basename_noext = os.path.splitext(os.path.basename(frame_filename))[0]
        overlay_img_path = os.path.join(
            video_output_folder, f"{basename_noext}_{frame_index:06d}{frame_ext}"
        )

        overlay_img = cv2.imread(overlay_img_path)
        if overlay_img is not None:
            # Initialize overlay writer on first valid overlay frame
            if overlay_writer is None:
                h, w = overlay_img.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                overlay_writer = cv2.VideoWriter(overlay_video_path, fourcc, fps if fps > 0 else 30.0, (w, h))

            # Write overlay frame
            if overlay_writer is not None:
                overlay_writer.write(overlay_img)

            # Optionally write combined side-by-side frame
            if make_side_by_side:
                # Ensure both frames have the same size
                if overlay_img.shape[:2] != frame.shape[:2]:
                    overlay_img = cv2.resize(overlay_img, (frame.shape[1], frame.shape[0]))

                if combined_writer is None:
                    ch, cw = frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                    combined_writer = cv2.VideoWriter(combined_video_path, fourcc, fps if fps > 0 else 30.0, (cw * 2, ch))

                combined_frame = cv2.hconcat([frame, overlay_img])
                combined_writer.write(combined_frame)

        # Clean up temp frame to save disk space
        try:
            os.remove(frame_filename)
        except OSError:
            pass

        frame_index += 1

    cap.release()

    # Release writers
    if overlay_writer is not None:
        overlay_writer.release()
    if combined_writer is not None:
        combined_writer.release()

    # Remove the temp frames folder if empty
    try:
        os.rmdir(temp_frames_folder)
    except OSError:
        pass


def main():
    parser = make_parser()
    args = parser.parse_args()

    os.makedirs(args.output_folder, exist_ok=True)
    temp_root = os.path.join(args.output_folder, "_temp_frames")
    os.makedirs(temp_root, exist_ok=True)

    estimator = HumanMeshEstimator()

    video_patterns = ["*.mp4", "*.avi", "*.mov", "*.mkv", "*.MP4", "*.AVI", "*.MOV", "*.MKV"]
    video_paths = []
    for pattern in video_patterns:
        video_paths.extend(glob(os.path.join(args.video_folder, pattern)))

    if not video_paths:
        print(f"[WARN] No videos found in: {args.video_folder}")
        return

    for video_path in video_paths:
        extract_and_process_video(
            video_path,
            estimator,
            args.output_folder,
            temp_root,
            args.frame_ext,
            args.make_side_by_side,
        )

    # Remove the shared temp root if empty
    try:
        os.rmdir(temp_root)
    except OSError:
        pass


if __name__ == "__main__":
    main()


