import os

if __name__ == '__main__':
    tracking_uri = os.path.abspath(os.path.join(os.path.dirname(__file__), "mlruns"))
    os.makedirs(tracking_uri, exist_ok=True)

    # Start local MLflow UI server
    os.system(f"mlflow ui --backend-store-uri {tracking_uri} --port 5000")
