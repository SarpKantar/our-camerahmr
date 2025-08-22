import gradio as gr
import cv2
import os
import sys
import tempfile
import numpy as np
import argparse
from glob import glob

# Add parent directory to path to import from main project
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(parent_dir)

# Change to parent directory so relative paths work correctly
os.chdir(parent_dir)

from mesh_estimator import HumanMeshEstimator

def process_image_headless(estimator, image_path, output_folder, img_idx):
    """
    Process image without 3D mesh rendering (headless mode)
    Only performs human detection and saves basic output
    """
    import torch
    from torchvision.transforms import Normalize
    from core.datasets.dataset import Dataset
    from core.utils import recursive_to
    
    # Load and preprocess image
    img_cv2 = cv2.imread(image_path)
    if img_cv2 is None:
        return
        
    img_rgb = cv2.cvtColor(img_cv2, cv2.COLOR_BGR2RGB)
    
    # Human detection
    det_out = estimator.vitdet_model(img_cv2)
    det_instances = det_out['instances']
    valid_idx = (det_instances.pred_classes == 0) & (det_instances.scores > 0.5)
    pred_bboxes = det_instances.pred_boxes.tensor[valid_idx].cpu().numpy()
    
    if len(pred_bboxes) == 0:
        # No humans detected - save original image as fallback
        basename = os.path.splitext(os.path.basename(image_path))[0]
        output_path = os.path.join(output_folder, f"{basename}_{img_idx:06d}.jpg")
        cv2.imwrite(output_path, img_cv2)
        return
    
    # For headless mode, just save the original image with bounding box overlay
    img_with_bbox = img_cv2.copy()
    for bbox in pred_bboxes:
        x1, y1, x2, y2 = bbox.astype(int)
        cv2.rectangle(img_with_bbox, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img_with_bbox, 'Person Detected', (x1, y1-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    
    # Save the result
    basename = os.path.splitext(os.path.basename(image_path))[0]
    output_path = os.path.join(output_folder, f"{basename}_{img_idx:06d}.jpg")
    cv2.imwrite(output_path, img_with_bbox)

def process_single_image_simple(estimator, image_array):
    """
    Simple wrapper around the original demo.py functionality
    Uses the existing HumanMeshEstimator.process_image method
    """
    # Ensure image is in the correct format for OpenCV
    if image_array.dtype != np.uint8:
        if image_array.max() <= 1.0:
            image_array = (image_array * 255).astype(np.uint8)
        else:
            image_array = image_array.astype(np.uint8)
    
    # Convert RGB to BGR for OpenCV
    img_cv2 = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
        
    # Create temporary directories for input and output
    with tempfile.TemporaryDirectory() as temp_dir:
        # Save input image
        input_path = os.path.join(temp_dir, "input.jpg")
        cv2.imwrite(input_path, img_cv2)
        
        # Process using original demo.py method
        try:
            estimator.process_image(input_path, temp_dir, 0)
            
            # Find output files (using the naming convention from mesh_estimator.py)
            overlay_files = glob(os.path.join(temp_dir, "*_000000.jpg"))

            overlay_image = None
            
            # Read overlay image if exists
            if overlay_files:
                overlay_bgr = cv2.imread(overlay_files[0])
                if overlay_bgr is not None:
                    overlay_image = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)
            
            if overlay_image is None:
                return None, "No humans detected in the image"
            
            return overlay_image, "Processing completed successfully!"
            
        except Exception as e:
            return None, f"Error processing image: {str(e)}"


def process_single_image_headless(estimator, image_array):
    """
    Headless image processing: detect humans and draw bounding boxes without 3D rendering
    """
    # Ensure image is in the correct format for OpenCV
    if image_array.dtype != np.uint8:
        if image_array.max() <= 1.0:
            image_array = (image_array * 255).astype(np.uint8)
        else:
            image_array = image_array.astype(np.uint8)

    img_cv2 = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)

    with tempfile.TemporaryDirectory() as temp_dir:
        input_path = os.path.join(temp_dir, "input.jpg")
        cv2.imwrite(input_path, img_cv2)

        try:
            process_image_headless(estimator, input_path, temp_dir, 0)

            overlay_files = glob(os.path.join(temp_dir, "*_000000.jpg"))

            overlay_image = None
            if overlay_files:
                overlay_bgr = cv2.imread(overlay_files[0])
                if overlay_bgr is not None:
                    overlay_image = cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)

            if overlay_image is None:
                return None, "No humans detected in the image (headless mode)"

            return overlay_image, "Processed in headless mode (no 3D mesh overlay)"

        except Exception as e:
            return None, f"Error processing image (headless): {str(e)}"


def process_video_simple(estimator, video_path):
    """
    Simple wrapper around the demo_video.py functionality
    Uses the existing video processing pipeline with headless support
    """
    try:
        # Test if we can create a renderer (OpenGL context available)
        test_renderer_available = True
        try:
            # Try to set up virtual display for headless environments
            os.environ['PYOPENGL_PLATFORM'] = 'egl'
            
            # Try to create a test renderer
            from core.utils.renderer_pyrd import Renderer
            test_renderer = Renderer(focal_length=600, img_w=256, img_h=256, faces=estimator.smpl_model.faces)
            test_renderer.delete()
            print("✅ OpenGL rendering available - full 3D mesh overlay will be generated")
        except Exception as e:
            print(f"⚠️ Warning: OpenGL rendering not available: {e}")
            print("📹 Video processing will continue with human detection only (no 3D mesh overlay)")
            test_renderer_available = False
        
        # Create temporary output directory
        with tempfile.TemporaryDirectory() as temp_output_dir:
            temp_root = os.path.join(temp_output_dir, "_temp_frames")
            os.makedirs(temp_root, exist_ok=True)
            
            # Extract video info
            video_basename = os.path.splitext(os.path.basename(video_path))[0]
            video_output_folder = os.path.join(temp_output_dir, video_basename)
            os.makedirs(video_output_folder, exist_ok=True)
            
            # Process video using the same logic as demo_video.py
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return None, f"Failed to open video: {video_path}"
            
            fps = cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            # Prepare video writer
            overlay_video_path = os.path.join(video_output_folder, f"{video_basename}_output.mp4")
            overlay_writer = None
            
            temp_frames_folder = os.path.join(temp_root, video_basename)
            os.makedirs(temp_frames_folder, exist_ok=True)
            
            frame_index = 0
            processed_frames = 0
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Save frame temporarily
                frame_filename = os.path.join(temp_frames_folder, f"{video_basename}_{frame_index:06d}.jpg")
                cv2.imwrite(frame_filename, frame)
                
                # Process frame using original pipeline (with headless support)
                if test_renderer_available:
                    estimator.process_image(frame_filename, video_output_folder, frame_index)
                else:
                    # Use headless processing (without 3D mesh overlay)
                    process_image_headless(estimator, frame_filename, video_output_folder, frame_index)
                
                # Find overlay image
                basename_noext = os.path.splitext(os.path.basename(frame_filename))[0]
                overlay_img_path = os.path.join(video_output_folder, f"{basename_noext}_{frame_index:06d}.jpg")
                
                overlay_img = cv2.imread(overlay_img_path)
                if overlay_img is not None:
                    # Initialize writer on first valid frame
                    if overlay_writer is None:
                        h, w = overlay_img.shape[:2]
                        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                        overlay_writer = cv2.VideoWriter(overlay_video_path, fourcc, fps if fps > 0 else 30.0, (w, h))
                    
                    # Write overlay frame
                    overlay_writer.write(overlay_img)
                    processed_frames += 1
                
                # Clean up temp frame
                try:
                    os.remove(frame_filename)
                except OSError:
                    pass
                
                frame_index += 1
                
                # Progress update every 30 frames
                if frame_index % 30 == 0:
                    print(f"Processed {frame_index}/{total_frames} frames...")
            
            cap.release()
            if overlay_writer:
                overlay_writer.release()
            
            if processed_frames == 0:
                if test_renderer_available:
                    return None, "No humans detected in any frames"
                else:
                    return None, "No humans detected in any frames (processed in headless mode)"
            
            # Copy output video to permanent location
            output_video_path = tempfile.NamedTemporaryFile(suffix='_output.mp4', delete=False).name
            
            if os.path.exists(overlay_video_path):
                with open(overlay_video_path, 'rb') as src, open(output_video_path, 'wb') as dst:
                    dst.write(src.read())
            
            status_msg = f"Successfully processed {processed_frames} frames from {total_frames} total frames"
            if not test_renderer_available:
                status_msg += "\n⚠️ Note: Processed in headless mode (human detection only, no 3D mesh overlay due to OpenGL limitations)"
            return output_video_path, status_msg
            
    except Exception as e:
        return None, f"Error processing video: {str(e)}"


def create_demo(share=False, port=7860):
    """Create and launch the Gradio demo"""
    
    # Initialize the estimator (this may take a few seconds)
    print("Loading CameraHMR model...")
    estimator = HumanMeshEstimator()  # Use original class directly
    print("Model loaded successfully!")
    
    # Probe renderer availability once (OpenGL/EGL)
    renderer_available = True
    try:
        os.environ['PYOPENGL_PLATFORM'] = 'egl'
        from core.utils.renderer_pyrd import Renderer
        test_renderer = Renderer(focal_length=600, img_w=256, img_h=256, faces=estimator.smpl_model.faces)
        test_renderer.delete()
        print("✅ OpenGL rendering available - full 3D mesh overlay will be generated")
    except Exception as e:
        renderer_available = False
        print(f"⚠️ OpenGL rendering not available at launch: {e}")
        print("🔁 Falling back to headless mode for image/video where needed")
    
    def process_image(image):
        """Main processing function for Gradio interface"""
        if image is None:
            return None, "Please upload an image"
        
        try:
            # Debug information
            print(f"Input image shape: {image.shape}, dtype: {image.dtype}")
            print(f"Image value range: [{image.min():.3f}, {image.max():.3f}]")
            
            # Prefer full renderer if available; otherwise use headless fallback
            if renderer_available:
                overlay_img, status_info = process_single_image_simple(estimator, image)
            else:
                overlay_img, status_info = process_single_image_headless(estimator, image)
            
            return overlay_img, status_info
            
        except Exception as e:
            import traceback
            error_details = traceback.format_exc()
            print(f"Error details:\n{error_details}")
            # If an EGL/OpenGL error slipped through, attempt headless fallback once
            try:
                overlay_img, status_info = process_single_image_headless(estimator, image)
                return overlay_img, status_info
            except Exception:
                return None, f"Error processing image: {str(e)}"
    
    def process_video(video):
        """Main video processing function for Gradio interface"""
        if video is None:
            return None, "Please upload a video"
        
        try:
            print(f"Processing video: {video}")
            
            # Use the video processing wrapper
            output_video, status_info = process_video_simple(estimator, video)
            
            return output_video, status_info
            
        except Exception as e:
            import traceback
            error_details = traceback.format_exc()
            print(f"Error details:\n{error_details}")
            return None, f"Error processing video: {str(e)}"
    
    # Create Gradio interface
    with gr.Blocks(title="CameraHMR Demo", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # CameraHMR: Aligning People with Perspective - Demo
        
        Process images or videos containing people to get 3D human mesh recovery results.
        """)
        
        with gr.Tabs():
            with gr.TabItem("📸 Image Processing"):
                gr.Markdown("Upload an image to get 3D mesh overlay.")

                with gr.Row():
                    with gr.Column():
                        input_image = gr.Image(label="Upload Image", type="numpy", height=400, format="RGB")
                        process_img_btn = gr.Button("🚀 Process Image", variant="primary", size="lg")
                    with gr.Column():
                        output_image = gr.Image(label="3D Mesh Overlay Result", height=400)

                img_status_text = gr.Textbox(label="Status", lines=2, interactive=False)

                process_img_btn.click(
                    fn=process_image,
                    inputs=[input_image],
                    outputs=[output_image, img_status_text],
                )
                input_image.change(
                    fn=process_image,
                    inputs=[input_image],
                    outputs=[output_image, img_status_text],
                )

            with gr.TabItem("🎬 Video Processing"):
                gr.Markdown("Upload a video to get 3D mesh overlay video.")
                with gr.Row():
                    with gr.Column():
                        input_video = gr.Video(label="Upload Video", height=400)
                        process_vid_btn = gr.Button("🚀 Process Video", variant="primary", size="lg")
                    with gr.Column():
                        output_video = gr.Video(label="3D Mesh Overlay Video", height=400)

                vid_status_text = gr.Textbox(label="Status", lines=2, interactive=False)

                process_vid_btn.click(
                    fn=process_video,
                    inputs=[input_video],
                    outputs=[output_video, vid_status_text],
                )
    
    return demo, port, share


def make_parser():
    """Create argument parser for command line options"""
    parser = argparse.ArgumentParser(description='CameraHMR Gradio Demo')
    parser.add_argument("--port", type=int, default=7860,
                        help="Port for Gradio interface (default: 7860)")
    parser.add_argument("--share", action="store_true",
                        help="Create public shareable link via Gradio")
    parser.add_argument("--no-auto-install", action="store_true",
                        help="Don't automatically install gradio if missing")
    return parser


if __name__ == "__main__":
    # Parse command line arguments
    parser = make_parser()
    args = parser.parse_args()
    
    # Add gradio to requirements if not already present
    try:
        import gradio
    except ImportError:
        if not args.no_auto_install:
            print("Installing gradio...")
            os.system("pip install gradio")
            import gradio as gr
        else:
            print("Error: Gradio not found. Install with: pip install gradio")
            sys.exit(1)
    
    # Create and launch demo
    demo, port, share = create_demo(share=args.share, port=args.port)
    
    print(f"\n🎉 Starting CameraHMR Gradio Demo on port {port}...")
    
    if args.share:
        print("📡 Creating public shareable link...")
        print("🌍 This will be accessible from anywhere on the internet!")
    else:
        print("🌐 Server will be accessible from any IP address")
        print(f"🔗 Access via: http://YOUR_SERVER_IP:{port}")
    
    print("⏳ Loading model and starting server...")
    
    demo.launch(
        server_name="0.0.0.0",  # Allow external access from any IP
        server_port=port,
        share=args.share,  # Create public link if requested
        debug=True,
        show_error=True
    )