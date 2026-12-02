#!/usr/bin/env bash
set -e

echo "Starting FastAPI backend on port 8000..."
uvicorn api:app --host 127.0.0.1 --port 8000 > uvicorn.log 2>&1 &
BACKEND_PID=$!

echo "Waiting for FastAPI backend to be ready..."
for i in {1..15}; do
    if curl -s http://127.0.0.1:8000/health > /dev/null; then
        echo "FastAPI backend is up and running!"
        break
    fi
    sleep 1
done

# Verify backend health
if ! curl -s http://127.0.0.1:8000/health > /dev/null; then
    echo "ERROR: FastAPI backend failed to start. Uvicorn logs:"
    cat uvicorn.log
    exit 1
fi

echo "Starting Streamlit frontend on port ${PORT:-7860}..."
PORT="${PORT:-7860}"
exec streamlit run app.py --server.port="${PORT}" --server.address=0.0.0.0
