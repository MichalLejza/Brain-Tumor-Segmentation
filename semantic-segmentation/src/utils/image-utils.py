import os
import SimpleITK as sitk
import numpy as np
import yaml


def get_all_file_types() -> list[str]:
    """

    :return:
    """
    with open(os.path.join('../..', 'config', 'data.yaml'), 'r') as f:
        config = yaml.safe_load(f)
    data_path: str = config['data']['raw_dir']



def open_image(dir_path: str) -> dict:
    """
    Opens files from a directory that contains several BraTS images
    :param dir_path: complete path to folder
    :return: dict: {'t1': ..., 't1ce': ..., 't2': ..., 'flair': ..., 'seg': ...} as numpy arrays
    """

    keys: list['str'] = ['t1n']


if __name__ == '__main__':
    get_all_file_types()