import os
import subprocess
import socket
from pathlib import Path

from server.utils.config_loader import MLFlowConfig


def _is_port_available(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        return sock.connect_ex((host, port)) != 0


def start_mlflow_server(config: MLFlowConfig) -> None:
    tracking_dir = str(Path(config.tracking_uri).absolute())
    artifact_dir = str(Path(config.artifact_root).absolute())

    os.makedirs(tracking_dir, exist_ok=True)
    os.makedirs(artifact_dir, exist_ok=True)

    host = config.server.host
    port = config.server.port
    workers = config.server.workers
    enable_ui = config.server.enable_ui

    print("\n===== MLFlow Server Initialization =====")
    print(f"[INFO] Tracking URI:      {tracking_dir}")
    print(f"[INFO] Artifact Root:     {artifact_dir}")
    print(f"[INFO] Host:              {host}")
    print(f"[INFO] Port:              {port}")
    print(f"[INFO] Workers:           {workers}")
    print(f"[INFO] UI Enabled:        {enable_ui}")
    print("========================================\n")

    # Check if port is free
    if not _is_port_available(host, port):
        print(f"[ERROR] Port {port} is already in use.")
        return

    # Base command
    command = [
        "mlflow", "server",
        "--backend-store-uri", tracking_dir,
        "--default-artifact-root", artifact_dir,
        "--host", host,
        "--port", str(port)
    ]

    # Gunicorn workers
    if workers > 1:
        command += [
            "--gunicorn-opts",
            f"workers={workers},timeout=120"
        ]

    # Disable UI — correct way
    if not enable_ui:
        os.environ["MLFLOW_UI_DISABLED"] = "true"

    print("[INFO] Running MLFlow server...")
    print("[DEBUG] Command:", " ".join(command))

    try:
        subprocess.run(
            command,
            check=True
        )
    except KeyboardInterrupt:
        print("\n[INFO] MLFlow server terminated manually.")
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] MLFlow server failed to start: {e}")
