#!/bin/bash

# Kill any existing processes on ports 8000 and 5173
echo "Cleaning up existing processes..."
kill -9 $(lsof -t -i:8000) 2>/dev/null
kill -9 $(lsof -t -i:5173) 2>/dev/null

echo "Starting Backend (Python)..."
cd backend
source venv/bin/activate
# Run backend in background
python3 -m uvicorn api.main:app --host 0.0.0.0 --port 8000 &
cd ..

echo "Starting Frontend (React)..."
cd frontend
# Run frontend in background
npm run dev &
cd ..

echo "------------------------------------------------"
echo "Project is starting!"
echo "Wait 5-10 seconds, then open:"
echo "http://localhost:5173"
echo "------------------------------------------------"
echo "Press Ctrl+C to stop both later (or close the terminal)."
# Wait for both processes
wait
