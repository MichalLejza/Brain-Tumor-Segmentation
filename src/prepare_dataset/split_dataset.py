import os
import shutil


def split_dataset(
    main_folder: str,
    additional_folder: str | None,
    dest_path: str,
    train_num: int,
    test_num: int,
    val_num: int,
) -> None:
    """
    Split a dataset stored as patient/subject folders into train/val/test directories.

    The function copies whole folders (not individual files) into:
        <dest_path>/train
        <dest_path>/val
        <dest_path>/test

    The split is constructed as follows:
      - The 2025 source directory is listed and sorted.
      - The first `test_num` folders go to test.
      - The next `val_num` folders go to val.
      - The remaining 2025 folders go to train.
      - If the number of train folders from 2025 is not enough to reach `train_num`,
        additional folders are taken from the 2023 source directory (sorted) and appended
        to the train split.

    Destination subfolders are named using a running integer counter (dir_number), so
    copied folders become:
        train/0, train/1, ...
        val/N, test/M, ...

    Notes:
      - The function assumes `train_num`, `val_num`, and `test_num` are consistent with
        the available data. No explicit validation is performed here to avoid changing
        runtime behavior.
      - shutil.copytree requires the destination folder not to exist.

    :param main_folder: Path containing folders from the 2025 dataset version.
    :param additional_folder: Path containing folders from the 2023 dataset version.
    :param dest_path: Output root directory where train/val/test will be created.
    :param train_num: Target number of training folders in total.
    :param test_num: Number of folders to copy into the test split (from 2025 source).
    :param val_num: Number of folders to copy into the validation split (from 2025 source).
    :return: None
    """
    # Create destination structure
    os.makedirs(dest_path, exist_ok=True)
    os.makedirs(os.path.join(dest_path, "train"), exist_ok=True)
    os.makedirs(os.path.join(dest_path, "test"), exist_ok=True)
    os.makedirs(os.path.join(dest_path, "val"), exist_ok=True)

    dir_number: int = 0

    # Split folders from the 2025 dataset (deterministic order)
    folders_2025: list[str] = sorted(os.listdir(main_folder))
    test_folders: list[str] = folders_2025[:test_num]
    val_folders: list[str] = folders_2025[test_num : test_num + val_num]
    train_folders: list[str] = folders_2025[test_num + val_num :]

    # Copy test split
    for folder in test_folders:
        source_path_folder: str = os.path.join(main_folder, folder)
        dest_path_folder: str = os.path.join(dest_path, "test", str(dir_number))
        shutil.copytree(source_path_folder, dest_path_folder)
        dir_number += 1

    # Copy validation split
    for folder in val_folders:
        source_path_folder = os.path.join(main_folder, folder)
        dest_path_folder = os.path.join(dest_path, "val", str(dir_number))
        shutil.copytree(source_path_folder, dest_path_folder)
        dir_number += 1

    # Copy training split (remaining 2025 folders)
    for folder in train_folders:
        source_path_folder = os.path.join(main_folder, folder)
        dest_path_folder = os.path.join(dest_path, "train", str(dir_number))
        shutil.copytree(source_path_folder, dest_path_folder)
        dir_number += 1

    if additional_folder is not None:
        # Determine how many folders must be borrowed from the 2023 dataset to reach train_num
        size_2023: int = train_num - (len(os.listdir(main_folder)) - test_num - val_num)
        folders_2023: list[str] = sorted(os.listdir(additional_folder))
        folders_2023 = folders_2023[:size_2023]

        # Copy additional training folders from 2023 dataset (if needed)
        for folder in folders_2023:
            source_path_folder = os.path.join(additional_folder, folder)
            dest_path_folder = os.path.join(dest_path, "train", str(dir_number))
            shutil.copytree(source_path_folder, dest_path_folder)
            dir_number += 1
