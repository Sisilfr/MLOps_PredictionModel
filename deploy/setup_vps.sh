#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_DIR"

echo "==> Updating apt and installing system dependencies..."
sudo apt-get update -y
sudo apt-get install -y python3 python3-venv python3-pip libgomp1

echo "==> Creating Python virtual environment..."
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements-api.txt

if [ ! -f .env ]; then
  cp .env.example .env
  echo "==> Created .env from .env.example (edit API_KEY if needed)"
fi

echo "==> Verifying .joblib model inference..."
python verify_model.py

echo "==> Creating systemd service fraud-api..."
SERVICE_USER="$(whoami)"
sudo tee /etc/systemd/system/fraud-api.service > /dev/null <<EOF
[Unit]
Description=Bank Fraud Detection FastAPI Service (Case A)
After=network.target

[Service]
User=${SERVICE_USER}
WorkingDirectory=${APP_DIR}
EnvironmentFile=${APP_DIR}/.env
ExecStart=${APP_DIR}/.venv/bin/uvicorn app:app --host 0.0.0.0 --port 8000
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable fraud-api
sudo systemctl restart fraud-api

if command -v ufw >/dev/null 2>&1 && sudo ufw status | grep -q "Status: active"; then
  sudo ufw allow 8000/tcp
fi

echo "==> Deployment complete! Checking service status..."
sudo systemctl status fraud-api --no-pager
