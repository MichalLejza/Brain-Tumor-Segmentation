import random
from pathlib import Path


class DatasetIndexer:
    """
    Utility for indexing a dataset stored in a directory-per-patient structure.

    The expected layout is:

      - root_dir/
          - patient_001/
              - slice_000.npy
              - slice_001.npy
              - mask_000.npy      (optional per-slice)
              - mask_001.npy      (optional per-slice)
          - patient_002/
              - ...

    The index produced by this class is a list of tuples:
        (image_path, mask_path_or_none)

    Optionally, the index can be downsampled to a given fraction of files using a
    deterministic random seed (defaults to 42).
    """

    def __init__(self, path: str, percent: float) -> None:
        """
        Create an index of (slice, mask) file pairs found under `path`.

        :param path: Root directory containing patient subdirectories.
        :param percent: Fraction of discovered slice files to keep (1.0 keeps all).
                        If lower than 1.0, a random subset is selected using a fixed seed.
        """
        self.data_path: str = path
        self.percent: float = percent
        self.split: list[tuple[str, str | None]] = self.build_split(path=path, percent=percent)

    @staticmethod
    def build_split(path: str, percent: float, seed: int = 42) -> list[tuple[str, str | None]]:
        """
        Scan the dataset directory and build a list of (slice_path, mask_path_or_none).

        The method:
          1) Iterates over patient subdirectories in sorted order.
          2) Collects slice_*.npy files and optional mask_*.npy files.
          3) Matches masks to slices by the shared identifier in the filename.
          4) Optionally samples a subset if `percent < 1.0`.

        :param path: Root directory containing patient subdirectories.
        :param percent: Fraction of entries to keep (1.0 keeps all).
        :param seed: Random seed used when sampling is enabled.
        :return: List of tuples (image_path, mask_path_or_none).
        """
        indexed: list[tuple[str, str | None]] = []
        split_path: Path = Path(path)

        for patient_path in sorted(split_path.iterdir()):
            if not patient_path.is_dir():
                continue

            image_files: list[Path] = sorted(patient_path.glob("slice_*.npy"))
            mask_files: list[Path] = sorted(patient_path.glob("mask_*.npy"))

            # Pair by the shared index: slice_012.npy <-> mask_012.npy.
            mask_by_slice_id: dict[str, Path] = {
                mask_file.stem.replace("mask_", ""): mask_file for mask_file in mask_files
            }
            for image_file in image_files:
                mask_file: Path | None = mask_by_slice_id.get(image_file.stem.replace("slice_", ""))
                indexed.append((str(image_file), str(mask_file) if mask_file else None))

        if percent < 1.0:
            random.seed(seed)
            indexed = random.sample(indexed, int(percent * len(indexed)))

        return indexed

    def get_split(self) -> list[tuple[str, str | None]]:
        """
        Return the computed dataset split (list of file pairs).

        :return: List of tuples (image_path, mask_path_or_none).
        """
        return self.split

    def __repr__(self) -> str:
        """
        Return a human-readable description of the indexer and produced split.

        :return: String representation including path, count, and percent.
        """
        return (
            "DatasetIndexer(\n"
            f"\tFrom path: {self.data_path}\n"
            f"\tNumber of files: {len(self.split)}\n"
            f"\tPercent: {self.percent * 100}%\n)\n"
        )
