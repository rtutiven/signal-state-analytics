#!/bin/bash
APP_DIR="$HOME/signal-state-analytics"
URL="http://localhost:8501"
if [ ! -f "$APP_DIR/app.py" ]; then
  echo "Can't find the app at $APP_DIR"; read -n 1 -s -r -p "Press any key to close..."; exit 1
fi
if lsof -iTCP:8501 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Already running. Opening it..."; open "$URL"; exit 0
fi
cd "$APP_DIR" || exit 1
if [ ! -f ".venv/bin/activate" ]; then
  echo "First-time setup: installing libraries (about 2 minutes)..."
  python3 -m venv .venv && source .venv/bin/activate && pip install -q -r requirements.txt
else
  source .venv/bin/activate
fi
echo ""; echo "Starting Signal & State Analytics..."
echo "Keep this window open while you use the app. Close it to stop."; echo ""
streamlit run app.py
