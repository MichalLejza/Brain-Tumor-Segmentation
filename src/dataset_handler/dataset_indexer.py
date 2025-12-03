from src.config_load.data_load import *
import random



class DatasetIndexer:
    """

    """
    def __init__(self, path: str, percent: float):
        self.data_path = path
        self.percent = percent
        self.split: list[tuple[str, str | None]] = self._build_split(path=path, percent=percent)

    @staticmethod
    def _build_split(path: str, percent: float, seed: int = 42) -> list[tuple[str, str | None]]:
        indexed: list[tuple[str, str | None]] = []
        split_path = Path(path)
        for patient_path in sorted(split_path.iterdir()):
            if not patient_path.is_dir():
                continue
            image_files = sorted(patient_path.glob('slice_*.npy'))
            mask_files = sorted(patient_path.glob('mask_*.npy'))

            mask_map = {m.stem.replace('mask_', ''): m for m in mask_files}

            for image_file in image_files:
                slice_id = image_file.stem.replace('slice_', '')
                mask = mask_map.get(slice_id, None)
                indexed.append((str(image_file), str(mask) if mask else None))

        if percent < 1.0:
            random.seed(seed)
            total = len(indexed)
            target_size = int(percent * total)
            indexed = random.sample(indexed, target_size)

        return indexed

    def get_split(self) -> list[tuple[str, str | None]]:
        """

        :return:
        """
        return self.split

    def __repr__(self) -> str:
        """

        :return:
        """
        lines = ("DatasetIndexer(\n"
                 f"\tFrom path: {self.data_path}\n"
                 f"\tNumber of files: {len(self.split)}\n"
                 f"\tPercent: {self.percent * 100}%\n)\n")
        return lines
