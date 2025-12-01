from server.utils.utils import load_mlflow_config
from server.server_creation import start_mlflow_server


def main():
    config = load_mlflow_config()
    start_mlflow_server(config)


if __name__ == "__main__":
    main()
