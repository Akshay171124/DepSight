#!/bin/bash
# GCP startup script for Circular Dependency Detective (Ubuntu 22.04 VM with a GPU).
# Runs on every boot; safe to re-run: sudo google_metadata_script_runner startup

set -e

REPO_URL="https://github.com/Akshay171124/DepSight.git"
APP_DIR="/opt/cdd"

echo "Starting Circular Dependency Detective on GCP..."

apt-get update -y
apt-get install -y git curl

# Docker Engine with the compose plugin ("docker compose")
if ! command -v docker &> /dev/null; then
    echo "Installing Docker..."
    curl -fsSL https://get.docker.com -o /tmp/get-docker.sh
    sh /tmp/get-docker.sh
    rm /tmp/get-docker.sh
fi

# Get the code
if [ ! -d "$APP_DIR/.git" ]; then
    git clone "$REPO_URL" "$APP_DIR"
else
    git -C "$APP_DIR" pull --ff-only || echo "git pull failed; using the existing checkout"
fi
cd "$APP_DIR"
mkdir -p project_to_analyze output

# docker-compose.yml reserves an NVIDIA GPU; without the NVIDIA container
# runtime, compose fails with "could not select device driver nvidia".
if ! docker info 2>/dev/null | grep -qi nvidia; then
    echo "⚠️ NVIDIA container runtime not found; not starting the containers."
    echo "   Install the NVIDIA driver and nvidia-container-toolkit (GCP_DEPLOYMENT.md, Step 3),"
    echo "   then re-run: sudo google_metadata_script_runner startup"
    exit 0
fi

echo "Starting Docker containers..."
docker compose up -d --build

# The first start downloads the model into the ollama volume
docker compose exec -T ollama ollama pull "${OLLAMA_MODEL:-codellama:13b}" || \
    echo "⚠️ Model pull failed; retry: docker compose exec ollama ollama pull codellama:13b"

echo "Waiting for Streamlit..."
for _ in $(seq 1 30); do
    if curl -fs http://localhost:8501/_stcore/health > /dev/null; then
        echo "✅ Streamlit is running on port 8501"
        break
    fi
    sleep 10
done

echo "Access the application at: http://$(curl -s -H 'Metadata-Flavor: Google' \
  http://metadata.google.internal/computeMetadata/v1/instance/network-interfaces/0/access-configs/0/external-ip):8501"
