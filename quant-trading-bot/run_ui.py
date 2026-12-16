#!/usr/bin/env python
"""
QuantBot UI Launcher
====================
Quick launcher for the Streamlit dashboard.

Usage:
    python run_ui.py

Or directly:
    streamlit run ui/app.py --server.port 8501
"""
import subprocess
import sys
import os

if __name__ == "__main__":
    ui_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ui", "app.py")
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", ui_path,
        "--server.port", "8501",
        "--server.headless", "false",
    ])
