def patient_id(case_name: str) -> str:
    """
    Return the patient identifier of a BraTS case folder.

    BraTS names cases ``BraTS-GLI-<patient>-<timepoint>``; follow-up scans of the same
    patient differ only in the last part:

        "BraTS-GLI-00000-000" -> "BraTS-GLI-00000"
        "BraTS-GLI-00000-001" -> "BraTS-GLI-00000"

    Names without a ``-`` are treated as their own patient.

    :param case_name: Case folder name.
    :return: Patient identifier shared by all timepoints of that patient.
    """
    return case_name.rsplit("-", 1)[0] if "-" in case_name else case_name


def get_file_modality(filename: str) -> str:
    """
    Modality tag of a BraTS file name: the part after the last "-" and before the first ".".

    Examples: "BraTS-GLI-00000-000-t1n.nii.gz" -> "t1n", "subject-123-seg.nii" -> "seg".
    """
    return filename.split("-")[-1].split(".")[0]
