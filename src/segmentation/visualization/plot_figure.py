import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_figure(patient_path: str, number: int) -> tuple[np.ndarray, np.ndarray]:
    """Load the `number`-th slice of a patient (in sorted file order) and the mask in the same position."""
    patient_dir: Path = Path(patient_path)
    slice_paths: list[Path] = sorted(patient_dir.glob("slice_*"))
    mask_paths: list[Path] = sorted(patient_dir.glob("mask_*"))
    return np.load(slice_paths[number]), np.load(mask_paths[number])


def find_grid_files(folder: Path, column_kinds: tuple[str, ...]) -> dict[int, dict[str, Path]]:
    """
    Find files named <kind>_<slice number>.npy (kind matched case-insensitively).

    :return: slice number -> {kind as written in `column_kinds`: path}.
    :raises FileNotFoundError: If no file matches.
    """
    kind_by_lowercase: dict[str, str] = {kind.lower(): kind for kind in column_kinds}
    pattern: re.Pattern[str] = re.compile(rf"^({'|'.join(map(re.escape, column_kinds))})_(\d+)\.npy$", re.IGNORECASE)
    found: dict[int, dict[str, Path]] = {}
    for file_path in folder.iterdir():
        match: re.Match[str] | None = pattern.match(file_path.name)
        if match:
            found.setdefault(int(match.group(2)), {})[kind_by_lowercase[match.group(1).lower()]] = file_path
    if not found:
        raise FileNotFoundError(f"No matching .npy files found in {folder}. Expected names like "
                                + ", ".join(f"{kind}_70.npy" for kind in column_kinds))
    return found


def select_slices(found: dict[int, dict[str, Path]], slice_numbers: list[int] | None,
                  column_kinds: tuple[str, ...]) -> list[int]:
    """
    Pick the requested slice numbers (all by default) and check each has a file for every column.

    :raises ValueError: If none of the requested slices exist.
    :raises FileNotFoundError: If a chosen slice is missing a column, listing every gap.
    """
    available: list[int] = sorted(found)
    chosen: list[int] = available if slice_numbers is None else [number for number in available
                                                                  if number in set(slice_numbers)]
    if not chosen:
        raise ValueError(f"None of the requested slice_numbers {slice_numbers} were found. Available: {available}")

    gaps: list[str] = [
        f"  slice {number}: missing {', '.join(kind for kind in column_kinds if kind not in found[number])}"
        for number in chosen if any(kind not in found[number] for kind in column_kinds)
    ]
    if gaps:
        raise FileNotFoundError("Missing required files for some slices:\n" + "\n".join(gaps)
                                + "\n\nFix the folder contents or pass slice_numbers to select complete slices.")
    return chosen


def load_grid_image(path: Path) -> np.ndarray:
    """
    :raises ValueError: If the array is not a 2D image or an (H, W, channels) image.
    """
    image: np.ndarray = np.load(path)
    if image.ndim not in (2, 3):
        raise ValueError(f"Unsupported array shape {image.shape} in {path}. Expected 2D or 3D image.")
    return image


def make_grid_figure_from_npy_folder(
    folder: str,
    out_path: str = "qualitative_grid.png",
    slice_numbers: list[int] | None = None,
    dpi: int = 300,
    figsize_per_cell: tuple[float, float] = (3.2, 3.2),
    col_titles: tuple[str, ...] = ("Ground Truth", "ReLU", "SiLU", "ELU"),
    show_row_labels: bool = True,
    cmap: str = "gray",
    vmin: float | None = None,
    vmax: float | None = None,
    column_kinds: tuple[str, ...] = ("mask", "ReLU", "SiLU", "ELU"),
) -> str:
    """
    Build the qualitative comparison figure of the thesis: one row per slice, one column
    per model (files <kind>_<slice number>.npy holding ready-to-show 2D or RGB(A) images).

    :param folder: Folder with the .npy images.
    :param out_path: Output file; the extension picks the format (PNG, PDF, ...).
    :param slice_numbers: Rows to include; all complete slices by default.
    :param dpi: Figure resolution.
    :param figsize_per_cell: Size of one panel in inches.
    :param col_titles: Column headers, one per entry of `column_kinds`.
    :param show_row_labels: Write "Slice N" next to every row.
    :param cmap: Color map for single-channel images.
    :param vmin: Lower color limit for single-channel images.
    :param vmax: Upper color limit for single-channel images.
    :param column_kinds: File name prefixes, one per column.
    :return: Absolute path of the saved figure.
    :raises NotADirectoryError: If `folder` is not a directory.
    """
    folder_path: Path = Path(folder).resolve()
    if not folder_path.is_dir():
        raise NotADirectoryError(f"Not a folder: {folder_path}")
    found: dict[int, dict[str, Path]] = find_grid_files(folder_path, column_kinds)
    rows: list[int] = select_slices(found, slice_numbers, column_kinds)

    figure, axes = plt.subplots(nrows=len(rows), ncols=len(column_kinds), squeeze=False, dpi=dpi,
                                figsize=(figsize_per_cell[0] * len(column_kinds), figsize_per_cell[1] * len(rows)))
    for column_index, title in enumerate(col_titles):
        axes[0, column_index].set_title(title, fontsize=12, pad=10)
    for row_index, slice_number in enumerate(rows):
        for column_index, kind in enumerate(column_kinds):
            axis: plt.Axes = axes[row_index, column_index]
            image: np.ndarray = load_grid_image(found[slice_number][kind])
            if image.ndim == 3 and image.shape[2] in (3, 4):
                axis.imshow(image, interpolation="nearest")
            else:
                axis.imshow(image, cmap=cmap, interpolation="nearest", vmin=vmin, vmax=vmax)
            axis.set_xticks([])
            axis.set_yticks([])
            axis.set_frame_on(False)
        if show_row_labels:
            axes[row_index, 0].set_ylabel(f"Slice {slice_number}", fontsize=11, rotation=90, labelpad=14,
                                          va="center")
    figure.tight_layout()

    output_path: Path = Path(out_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, bbox_inches="tight", pad_inches=0.03)
    plt.close(figure)
    return str(output_path)
