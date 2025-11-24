import os
import argparse
import subprocess


def run_mlflow_server():
    parser = argparse.ArgumentParser(description="Start MLflow tracking server.")

    parser.add_argument(
        "--port",
        type=int,
        default=5000,
        help="Port for MLflow UI."
    )

    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="Host for MLflow UI (default: 0.0.0.0 allows LAN access)."
    )

    parser.add_argument(
        "--tracking-dir",
        type=str,
        default="mlruns",
        help="Directory where MLflow will save experiments."
    )

    args = parser.parse_args()

    tracking_dir = os.path.abspath(args.tracking_dir)
    os.makedirs(tracking_dir, exist_ok=True)

    # set environment so your training code writes to the same location
    os.environ["MLFLOW_TRACKING_URI"] = tracking_dir

    cmd = [
        "mlflow", "ui",
        "--backend-store-uri", tracking_dir,
        "--default-artifact-root", tracking_dir,
        "--host", args.host,
        "--port", str(args.port)
    ]

    print(f"\n[MLflow] Starting UI server:")
    print(f" - Tracking URI : {tracking_dir}")
    print(f" - Host         : {args.host}")
    print(f" - Port         : {args.port}\n")

    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print("[ERROR] MLflow UI failed to start.")
        print(e)


if __name__ == "__main__":
    run_mlflow_server()
