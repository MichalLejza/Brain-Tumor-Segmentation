import os
import shutil
from itertools import groupby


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


def plan_split(
    main_cases: list[str],
    additional_cases: list[str] | None,
    train_num: int,
    test_num: int,
    val_num: int,
) -> dict[str, list[tuple[str, str]]]:
    """
    Decide which case goes to which split, guaranteeing that no patient is in two splits.

    - Main cases are sorted and grouped by patient. Whole patients are assigned in order:
      to test until it holds at least `test_num` cases, then to val until it holds at least
      `val_num`, and the rest to train. A split can therefore exceed its target by a few
      cases when a patient has several timepoints.
    - Additional cases top up train to `train_num`. A case is skipped if its patient is
      already in val or test, or if the same case ID is already in train (the BraTS 2023
      and 2025 releases contain the same cases under the same IDs).

    :param main_cases: Case folder names of the main source (e.g. BraTS 2025).
    :param additional_cases: Case folder names of the additional source (e.g. BraTS 2023).
    :param train_num: Target number of training cases in total.
    :param test_num: Minimum number of test cases (taken from the main source).
    :param val_num: Minimum number of validation cases (taken from the main source).
    :return: {"test" | "val" | "train": [(source, case_name), ...]} where source is
             "main" or "additional".
    """
    plan: dict[str, list[tuple[str, str]]] = {"test": [], "val": [], "train": []}

    for _patient, group in groupby(sorted(main_cases), key=patient_id):
        cases: list[str] = list(group)
        if len(plan["test"]) < test_num:
            split: str = "test"
        elif len(plan["val"]) < val_num:
            split = "val"
        else:
            split = "train"
        plan[split].extend(("main", case) for case in cases)

    held_out_patients: set[str] = {patient_id(case) for _source, case in plan["test"] + plan["val"]}
    train_cases: set[str] = {case for _source, case in plan["train"]}

    for case in sorted(additional_cases or []):
        if len(plan["train"]) >= train_num:
            break
        if patient_id(case) in held_out_patients or case in train_cases:
            continue
        plan["train"].append(("additional", case))
        train_cases.add(case)

    return plan


def split_dataset(
    main_folder: str,
    additional_folder: str | None,
    dest_path: str,
    train_num: int,
    test_num: int,
    val_num: int,
) -> None:
    """
    Split a dataset stored as one folder per case into train/val/test directories.

    The assignment is computed by :func:`plan_split` (patient-level, leakage-free) and
    whole case folders are copied into:
        <dest_path>/test/0, <dest_path>/test/1, ...
        <dest_path>/val/N, ...
        <dest_path>/train/M, ...
    using one running integer counter across all splits.

    Notes:
      - shutil.copytree requires the destination folders not to exist.
      - If the sources do not contain enough distinct cases, train ends up smaller than
        `train_num`; a warning is printed.

    :param main_folder: Path containing case folders of the main source (e.g. BraTS 2025).
    :param additional_folder: Path containing case folders used to top up train, or None.
    :param dest_path: Output root directory where train/val/test will be created.
    :param train_num: Target number of training cases in total.
    :param test_num: Minimum number of test cases.
    :param val_num: Minimum number of validation cases.
    """
    sources: dict[str, str | None] = {"main": main_folder, "additional": additional_folder}
    plan: dict[str, list[tuple[str, str]]] = plan_split(
        main_cases=os.listdir(main_folder),
        additional_cases=os.listdir(additional_folder) if additional_folder else None,
        train_num=train_num,
        test_num=test_num,
        val_num=val_num,
    )

    for split in ("train", "val", "test"):
        os.makedirs(os.path.join(dest_path, split), exist_ok=True)

    dir_number: int = 0
    for split in ("test", "val", "train"):
        for source, case in plan[split]:
            shutil.copytree(
                os.path.join(sources[source], case),
                os.path.join(dest_path, split, str(dir_number)),
            )
            dir_number += 1

    if len(plan["train"]) < train_num:
        print(f"[WARNING] Only {len(plan['train'])} distinct training cases available "
              f"(requested {train_num}).")
    print(f"[SPLIT] train: {len(plan['train'])}, val: {len(plan['val'])}, test: {len(plan['test'])}")
