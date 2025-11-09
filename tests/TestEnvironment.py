import importlib
import pytest
import torch
import yaml
from pathlib import Path
from packaging import version


REQUIRED_PACKAGES = {
    # --- Core ML ---
    "torch": "2.4.1",
    "torchvision": "0.19.1",
    "torchaudio": "2.4.1",

    # --- Data handling ---
    "numpy": "2.3.3",
    "pandas": None,
    "scikit-learn": None,
    "opencv-python": None,
    "PIL": None,
    "SimpleITK": None,

    # --- Augmentacje ---
    "albumentations": "1.4.0",
    "monai": "1.5.1",

    # --- Wizualizacja ---
    "matplotlib": None,
    "seaborn": None,
    "tqdm": None,

    # --- Trackowanie eksperymentów ---
    "mlflow_service": "3.5.0rc0",

    # --- Config & utils ---
    "yaml": None,
    "loguru": None,
}


@pytest.mark.parametrize("pkg, min_ver", REQUIRED_PACKAGES.items())
def test_package_installed_and_version(pkg, min_ver):
    """Sprawdza czy pakiet jest zainstalowany i opcjonalnie czy ma odpowiednią wersję."""
    try:
        module = importlib.import_module(pkg if pkg != "PIL" else "PIL.Image")
    except ImportError:
        pytest.fail(f"Package '{pkg}' is not installed")

    if min_ver:
        mod_ver = getattr(module, "__version__", None)
        if mod_ver is None:
            pytest.skip(f"Can't determine version for package '{pkg}'")
        assert version.parse(mod_ver) >= version.parse(min_ver), \
            f"Package '{pkg}' version {mod_ver} is lower than required {min_ver}"


def test_cuda_available():
    """Sprawdza, czy GPU jest dostępne."""
    assert torch.cuda.is_available(), "CUDA (GPU) is not available"


def test_dataset_config_exists_and_valid():
    """Sprawdza, czy dataset_config.yaml istnieje i zawiera poprawne ścieżki."""
    config_path = Path("config/dataset_config.yaml")
    assert config_path.exists(), "Missing config/dataset_config.yaml"

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    for split in ["training", "validation", "testing"]:
        path = cfg.get("data", {}).get(split)
        assert path, f"Missing path for split '{split}' in config"
        assert Path(path).exists(), f"Path for split '{split}' does not exist: {path}"
