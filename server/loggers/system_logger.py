import os
import platform
import mlflow
import torch
import psutil

from server.utils.config_loader import MLFlowConfig


class SystemLogger:
    def __init__(self, config: MLFlowConfig):
        self.config = config
        artifact_uri = mlflow.get_artifact_uri()
        self.logs_dir = os.path.join(
            artifact_uri.replace("file://", ""),
            config.artifact_structure.logs_dir
        )
        os.makedirs(self.logs_dir, exist_ok=True)

    @staticmethod
    def _collect_system_info() -> dict:
        info = {"os": platform.platform(), "python_version": platform.python_version(),
                "cpu_count": psutil.cpu_count(logical=True), "cpu_physical_cores": psutil.cpu_count(logical=False),
                "cpu_freq_mhz": psutil.cpu_freq().current if psutil.cpu_freq() else None,
                "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
                "torch_version": torch.__version__, "cuda_available": torch.cuda.is_available(),
                "cuda_version": torch.version.cuda, "cudnn_version": torch.backends.cudnn.version()}

        if torch.cuda.is_available():
            info["gpu_count"] = torch.cuda.device_count()
            for i in range(torch.cuda.device_count()):
                info[f"gpu_{i}_name"] = torch.cuda.get_device_name(i)
                info[f"gpu_{i}_capability"] = torch.cuda.get_device_capability(i)
                info[f"gpu_{i}_memory_total_mb"] = torch.cuda.get_device_properties(i).total_memory // (1024**2)
        else:
            info["gpu_count"] = 0

        return info

    def log_to_mlflow(self):
        if not self.config.logging.log_system_info:
            return
        info = self._collect_system_info()
        for key, value in info.items():
            mlflow.log_param(f"system_{key}", value)

        self._save_as_artifact(info)


    def _save_as_artifact(self, info: dict):
        file_path = os.path.join(self.logs_dir, "system_info.txt")
        with open(file_path, "w") as f:
            for key, value in info.items():
                f.write(f"{key}: {value}\n")
        mlflow.log_artifact(file_path, artifact_path=self.config.artifact_structure.logs_dir)
