#!/usr/bin/env bash
set -e

# Start FastAPI backend on port 8000 in background
uvicorn api:app --host 0.0.0.0 --port 8000 &

# Wait for FastAPI to start
sleep 3

# Start Streamlit frontend on Render's assigned PORT (defaulting to 7860)
PORT="${PORT:-7860}"
streamlit run app.py --server.port="${PORT}" --server.address=0.0.0.0
