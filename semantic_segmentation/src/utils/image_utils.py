import os
import SimpleITK as sitk
import numpy as np
import yaml


def get_all_file_types() -> list[str]:
    """

    :return:
    """
    with open(os.path.join('/home/michal/PycharmProjects/PracaInzynierska/semantic_segmentation', 'config', 'dataset_config.yaml'), 'r') as f:
        config = yaml.safe_load(f)
    data_path: str = config['data']['raw_dir']

    file_types: list[str] = []

    for root, dirs, files in os.walk(data_path):
        for file in files:
            if file.lower().endswith(('.nii.gz', '.nii')):
                filename_lower = file.lower()
                ending = filename_lower.split('-')[-1]
                file_type = ending.split('.')[0]
                if file_type not in file_types:
                    file_types.append(file_type)
    return file_types


def load_image_to_numpy(dir_path: str) -> dict[str, np.ndarray]:
    """
    Opens files from a directory that contains several BraTS images
    :param dir_path: complete path to folder
    :return: dict: {'t1': ..., 't1ce': ..., 't2': ..., 'flair': ..., 'seg': ...} as numpy arrays
    """

    keys: list['str'] = get_all_file_types()
    mapping: dict[str, np.ndarray] = {}

    for file in os.listdir(dir_path):
        file_lower = file.lower()
        ending = file_lower.split('-')[-1]
        file_type = ending.split('.')[0]

        if file_type not in keys:
            print("ERROR: File type not supported")
            continue

        mapping[file_type] = sitk.GetArrayFromImage(sitk.ReadImage(os.path.join(dir_path, file)))

    return mapping
