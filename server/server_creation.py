import os
import subprocess

from server.utils.config_loader import MLFlowConfig


def start_mlflow_server(config: MLFlowConfig) -> None:
    tracking_dir = config.tracking_uri
    artifact_dir = config.artifact_root

    os.makedirs(tracking_dir, exist_ok=True)
    os.makedirs(artifact_dir, exist_ok=True)

    host = config.server.host
    port = config.server.port

    print(f"[INFO] Starting MLFlow server...")
    print(f"[INFO] Tracking URI: {tracking_dir}")
    print(f"[INFO] Artifact Root: {artifact_dir}")
    print(f"[INFO] Host: {host}")
    print(f"[INFO] Port: {port}")
    print(f"[INFO] UI Enabled: {config.server.enable_ui}")

    command = [
        "mlflow", "server",
        "--backend-store-uri", tracking_dir,
        "--default-artifact-root", artifact_dir,
        "--host", host,
        "--port", str(port)
    ]

    if not config.server.enable_ui:
        command.append("--gunicorn-opts")
        command.append("disable-mlflow-ui=true")

    try:
        subprocess.run(command, check=True)
    except KeyboardInterrupt:
        print("[INFO] MLFlow server terminated manually.")
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] MLFlow server failed to start: {e}")
