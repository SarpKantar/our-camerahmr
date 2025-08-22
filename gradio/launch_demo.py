#!/usr/bin/env python3
"""
Simple launcher script for CameraHMR Gradio demo
"""

import os
import sys
import subprocess

def main():
    """Launch the Gradio demo with appropriate options"""
    
    print("🚀 CameraHMR Gradio Demo Launcher")
    print("=" * 40)
    
    # Get the directory containing this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    demo_script = os.path.join(script_dir, "demo_gradio.py")
    
    # Check if we're in the gradio subdirectory and change to parent if needed
    parent_dir = os.path.dirname(script_dir)
    if os.path.basename(script_dir) == 'gradio' and os.path.exists(os.path.join(parent_dir, 'data')):
        print(f"📁 Detected gradio subdirectory, using parent directory: {parent_dir}")
        # The demo script will handle the directory change
    
    if not os.path.exists(demo_script):
        print("❌ Error: demo_gradio.py not found!")
        return
    
    print("Choose an option:")
    print("1. 🌐 Local network access (accessible from your network)")
    print("2. 🌍 Public internet access (accessible from anywhere)")
    print("3. 🔧 Custom settings")
    print("4. ❓ Help")
    
    choice = input("\nEnter your choice (1-4): ").strip()
    
    if choice == "1":
        # Local network access
        print("\n🌐 Starting with local network access...")
        cmd = [sys.executable, demo_script]
        
    elif choice == "2":
        # Public internet access
        print("\n🌍 Starting with public internet access...")
        print("⚠️  Note: This creates a public link accessible from anywhere!")
        confirm = input("Continue? (y/N): ").strip().lower()
        if confirm != 'y':
            print("Cancelled.")
            return
        cmd = [sys.executable, demo_script, "--share"]
        
    elif choice == "3":
        # Custom settings
        print("\n🔧 Custom settings:")
        port = input("Port (default 7860): ").strip() or "7860"
        share = input("Create public link? (y/N): ").strip().lower() == 'y'
        
        cmd = [sys.executable, demo_script, "--port", port]
        if share:
            cmd.append("--share")
            
    elif choice == "4":
        # Help
        print("\n❓ Help:")
        print("1. Local network: Accessible from computers on your network via http://YOUR_IP:7860")
        print("2. Public internet: Creates a public https://xyz.gradio.live link")
        print("3. Custom: Set your own port and options")
        print("\nFor command line usage:")
        subprocess.run([sys.executable, demo_script, "--help"])
        return
        
    else:
        print("❌ Invalid choice!")
        return
    
    print(f"\n🔄 Running: {' '.join(cmd)}")
    print("🛑 Press Ctrl+C to stop the server")
    print("-" * 40)
    
    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\n\n👋 Demo stopped by user")
    except Exception as e:
        print(f"\n❌ Error running demo: {e}")

if __name__ == "__main__":
    main()
