#!/usr/bin/env bash
# Run ON THE AWS SERVER, from the unzipped bundle folder:   bash deploy/setup_ec2.sh
# Installs Docker (first time only), builds the image, and starts the API on port 80.
# Safe to run again after an update: it rebuilds and replaces the running container.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! command -v docker >/dev/null 2>&1; then
  echo ">> Installing Docker (first time only)"
  sudo apt-get update -y
  sudo apt-get install -y docker.io
  sudo systemctl enable --now docker          # Docker also starts by itself after a reboot / stop-start
fi

if [ ! -f .env ]; then
  echo "!! .env is missing. Copy it here first (it holds DATABASE_URL). Stopping."
  exit 1
fi

sed -i 's/\r$//' .env                          # Windows line endings would corrupt the database address

echo ">> Building the image (first time about 10-15 minutes; later builds reuse the package layers)"
sudo docker build -t nutriguard:1.0 .

echo ">> Starting the API"
sudo docker rm -f nutriguard >/dev/null 2>&1 || true
sudo docker run -d --name nutriguard --restart unless-stopped --env-file .env -p 80:8000 nutriguard:1.0

echo ">> Waiting for the models to load"
for i in $(seq 1 60); do
  if curl -fs http://localhost/health >/dev/null; then
    echo; curl -s http://localhost/health; echo
    IP=$(curl -s --max-time 3 https://checkip.amazonaws.com || true)
    echo ">> Ready. Open http://${IP:-YOUR-ELASTIC-IP}/demo  and  http://${IP:-YOUR-ELASTIC-IP}/docs"
    exit 0
  fi
  sleep 5; printf "."
done
echo; echo "!! Not ready after 5 minutes. Look at the log:  sudo docker logs --tail 50 nutriguard"
exit 1
