import argparse
from server.utils.utils import load_mlflow_config
from server.server_creation import start_mlflow_server


def main():
    parser = argparse.ArgumentParser(description="Start MLFlow Tracking Server")
    parser.add_argument(
        "--config", type=str, default=None, help="Optional path to MLflow config YAML"
    )
    args = parser.parse_args()

    try:
        config = load_mlflow_config(args.config)
    except Exception as e:
        print(f"[FATAL] Failed to load MLflow configuration: {e}")
        exit(1)

    print("\n=== MLFlow Server Configuration ===")
    print(config)
    print("===================================\n")

    # Start server
    try:
        start_mlflow_server(config)
    except Exception as e:
        print(f"[FATAL] Failed to start MLflow server: {e}")
        exit(1)


if __name__ == "__main__":
    main()
