#!/usr/bin/env python3
"""
Simple launcher for the Hybrid AI Stock Prediction System
"""

import os
import sys
import subprocess
import time

def main():
    """Launch both the dashboard and API server"""

    # Change to project root directory
    project_root = os.path.dirname(os.path.abspath(__file__))
    os.chdir(project_root)

    print("🚀 Starting Hybrid AI Stock Prediction System...")
    print("=" * 60)

    # Start API server in background
    print("📡 Starting API Server on port 5000...")
    api_process = subprocess.Popen([
        sys.executable, "-c",
        """
import sys
sys.path.insert(0, '.')
from src.api_server import api
api.run(host='0.0.0.0', port=5000, debug=False)
        """
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    # Wait a moment for API to start
    time.sleep(3)

    # Check if API is running
    try:
        import requests
        response = requests.get('http://localhost:5000/health', timeout=5)
        if response.status_code == 200:
            print("✅ API Server started successfully!")
        else:
            print("⚠️  API Server may have issues")
    except:
        print("⚠️  API Server status check failed")

    # Start dashboard
    print("📊 Starting Dashboard on port 8501...")
    dashboard_process = subprocess.Popen([
        sys.executable, "-m", "streamlit", "run", "app/dashboard.py",
        "--server.headless", "true", "--server.port", "8501"
    ], stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    # Wait a moment for dashboard to start
    time.sleep(5)

    print("\n" + "=" * 60)
    print("🎉 System Started Successfully!")
    print("📊 Dashboard: http://localhost:8501")
    print("📡 API Server: http://localhost:5000")
    print("🔗 API Health: http://localhost:5000/health")
    print("=" * 60)
    print("Press Ctrl+C to stop all services")

    try:
        # Keep running
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n🛑 Shutting down services...")
        api_process.terminate()
        dashboard_process.terminate()
        api_process.wait()
        dashboard_process.wait()
        print("✅ All services stopped")

if __name__ == "__main__":
    main()