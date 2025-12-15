import os
import shutil


def split_dataset(
        source_path_2025: str,
        source_path_2023: str,
        dest_path: str,
        train_num: int,
        test_num: int,
        val_num: int,
) -> None:
    os.makedirs(dest_path, exist_ok=True)
    os.makedirs(os.path.join(dest_path, 'train'), exist_ok=True)
    os.makedirs(os.path.join(dest_path, 'test'), exist_ok=True)
    os.makedirs(os.path.join(dest_path, 'val'), exist_ok=True)

    dir_number = 0
    folders_2025 = sorted(os.listdir(source_path_2025))
    test_folders = folders_2025[:test_num]
    val_folders = folders_2025[test_num:test_num + val_num]
    train_folders = folders_2025[test_num + val_num:]

    size_2023 = train_num - (len(os.listdir(source_path_2025)) - test_num - val_num)
    folders_2023 = sorted(os.listdir(source_path_2023))
    folders_2023 = folders_2023[:size_2023]

    for folder in test_folders:
        source_path_folder = os.path.join(source_path_2025, folder)
        dest_path_folder = os.path.join(dest_path, "test", str(dir_number))
        shutil.copytree(source_path_folder, dest_path_folder)
        dir_number += 1

    for folder in val_folders:
        source_path_folder = os.path.join(source_path_2025, folder)
        dest_path_folder = os.path.join(dest_path, "val", str(dir_number))
        shutil.copytree(source_path_folder, dest_path_folder)
        dir_number += 1

    for folder in train_folders:
        source_path_folder = os.path.join(source_path_2025, folder)
        dest_path_folder = os.path.join(dest_path, "train", str(dir_number))
        shutil.copytree(source_path_folder, dest_path_folder)
        dir_number += 1

    for folder in folders_2023:
        source_path_folder = os.path.join(source_path_2023, folder)
        dest_path_folder = os.path.join(dest_path, "train", str(dir_number))
        shutil.copytree(source_path_folder, dest_path_folder)
        dir_number += 1
