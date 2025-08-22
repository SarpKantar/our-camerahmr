# CameraHMR Gradio Demo

A user-friendly web interface for the CameraHMR 3D human mesh recovery model.

## Features

- 🖼️ **Single Image Processing**: Upload any image containing a person
- 🎯 **3D Mesh Overlay**: See the estimated 3D human mesh overlaid on your image
- 📁 **Downloadable Mesh**: Get the 3D mesh as an .obj file for use in 3D software
- 📷 **Camera Parameters**: View estimated camera focal length and field of view
- 🔍 **Detection Info**: See how many people were detected and confidence scores

## Quick Start Options

**Important:** Make sure you have the required model files in the `data/` directory before running.

### Option 1: Easy Launcher (Recommended)
```bash
cd gradio/
python launch_demo.py
```
Then choose from the interactive menu.

### Option 2: Direct Command Line

**From the gradio/ directory:**
```bash
cd gradio/
```

1. **Local network access** (accessible from your network):
   ```bash
   python demo_gradio.py
   ```

2. **Public internet access** (accessible from anywhere):
   ```bash
   python demo_gradio.py --share
   ```

3. **Custom port**:
   ```bash
   python demo_gradio.py --port 8080
   ```

4. **Public access with custom port**:
   ```bash
   python demo_gradio.py --share --port 8080
   ```

### Option 3: From Main Directory
You can also run from the main CameraHMR directory:
```bash
python gradio/demo_gradio.py --share
```

## Usage Tips

- **Best results**: Use clear, full-body images of people
- **Multiple people**: The model will process all detected people
- **Image formats**: Supports JPG, PNG, and other common formats
- **Processing time**: Usually takes 2-5 seconds per image
- **3D Mesh**: Download the .obj file to view in Blender, MeshLab, etc.

## Outputs Explained

### 3D Mesh Overlay
- The original image with the estimated 3D human mesh rendered on top
- Shows the model's understanding of the person's pose and shape

### 3D Mesh File (.obj)
- Standard 3D mesh format compatible with most 3D software
- Contains the SMPL mesh vertices and faces
- Can be imported into Blender, Maya, MeshLab, etc.

### Camera Parameters
- **Focal Length**: Estimated camera focal length in pixels
- **Field of View**: Vertical field of view in degrees
- **Camera Translation**: 3D position of the camera relative to the person
- **Image Size**: Width x Height of the processed image

### Detection Information
- Number of people detected in the image
- Confidence scores for each detection (0-1 scale)

## Troubleshooting

### "No humans detected"
- Make sure the person is clearly visible in the image
- Try images where the person takes up more of the frame
- Ensure good lighting and contrast

### "Error processing image"
- Check that the image file is not corrupted
- Try a different image format (JPG/PNG)
- Restart the demo if you encounter persistent errors

### Slow processing
- Processing time depends on your hardware (GPU recommended)
- Close other applications to free up memory
- Try smaller images if processing is very slow

## Technical Details

- **Model**: CameraHMR for 3D human mesh recovery
- **Detection**: Detectron2 for human detection
- **Rendering**: PyRender for mesh visualization
- **Interface**: Gradio for the web UI

## Requirements

- Python 3.8+
- CUDA-capable GPU (recommended)
- At least 4GB RAM
- All dependencies from `requirements.txt`

## Example Workflow

1. Upload an image of a person
2. Wait for processing (2-5 seconds)
3. View the 3D mesh overlay result
4. Download the .obj file if needed
5. Check camera parameters and detection info
6. Try another image!
