from pathlib import Path

import pytest

from segmentation.data.preprocessing import plan_split, split_dataset


def make_source(root: Path, case_ids: list[str]) -> Path:
    """A release folder with one (empty) case folder per id."""
    for case_id in case_ids:
        (root / case_id).mkdir(parents=True)
        (root / case_id / f"{case_id}-t1n.nii.gz").touch()
    return root


def cases_in(split_dir: Path) -> set[str]:
    """Case ids copied into a split folder (read back from the file names)."""
    return {path.name.rsplit("-", 1)[0] for path in split_dir.glob("*/*.nii.gz")}


def test_split_dataset_sizes_and_order(tmp_path: Path) -> None:
    cases: list[str] = [f"BraTS-GLI-{case_number:05d}-000" for case_number in range(10)]
    main: Path = make_source(tmp_path / "2025", cases)
    split_dataset(str(main), None, str(tmp_path / "out"), train_num=6, test_num=2, val_num=2)

    assert cases_in(tmp_path / "out" / "test") == set(cases[:2])
    assert cases_in(tmp_path / "out" / "val") == set(cases[2:4])
    assert cases_in(tmp_path / "out" / "train") == set(cases[4:])
    assert sorted(int(path.name) for path in (tmp_path / "out").glob("*/*")) == list(range(10))


def test_split_dataset_tops_up_train_from_additional_source(tmp_path: Path) -> None:
    main: Path = make_source(tmp_path / "2025", [f"BraTS-GLI-{case_number:05d}-000" for case_number in range(6)])
    extra: Path = make_source(tmp_path / "2023",
                              [f"BraTS-GLI-{case_number:05d}-000" for case_number in range(100, 110)])
    split_dataset(str(main), str(extra), str(tmp_path / "out"), train_num=7, test_num=1, val_num=1)

    assert len(list((tmp_path / "out" / "train").iterdir())) == 7


def test_split_dataset_never_puts_a_case_in_two_splits(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Mirrors the real data: both releases contain the same (sorted) case IDs."""
    cases: list[str] = [f"BraTS-GLI-{case_number:05d}-000" for case_number in range(6)]
    main: Path = make_source(tmp_path / "2025", cases)
    extra: Path = make_source(tmp_path / "2023", cases)
    split_dataset(str(main), str(extra), str(tmp_path / "out"), train_num=6, test_num=1, val_num=1)

    train: set[str] = cases_in(tmp_path / "out" / "train")
    assert not train & cases_in(tmp_path / "out" / "test")
    assert not train & cases_in(tmp_path / "out" / "val")
    assert len(list((tmp_path / "out" / "train").iterdir())) == 4  # no duplicates either
    assert "Only 4 distinct training cases" in capsys.readouterr().out


def test_plan_split_keeps_all_timepoints_of_a_patient_together() -> None:
    cases: list[str] = ["BraTS-GLI-00001-000", "BraTS-GLI-00001-001", "BraTS-GLI-00002-000",
             "BraTS-GLI-00002-001", "BraTS-GLI-00002-002", "BraTS-GLI-00003-000"]
    plan: dict[str, list[tuple[str, str]]] = plan_split(cases, None, train_num=10, test_num=1, val_num=1)

    assert [case for _source, case in plan["test"]] == ["BraTS-GLI-00001-000", "BraTS-GLI-00001-001"]
    assert [case for _source, case in plan["val"]] == ["BraTS-GLI-00002-000", "BraTS-GLI-00002-001",
                                                       "BraTS-GLI-00002-002"]
    assert [case for _source, case in plan["train"]] == ["BraTS-GLI-00003-000"]


def test_plan_split_skips_additional_cases_of_held_out_patients() -> None:
    main: list[str] = ["BraTS-GLI-00001-000", "BraTS-GLI-00002-000", "BraTS-GLI-00003-000"]
    additional: list[str] = ["BraTS-GLI-00001-001",  # follow-up of a test patient -> skipped
                  "BraTS-GLI-00003-000",  # duplicate of a train case  -> skipped
                  "BraTS-GLI-00004-000", "BraTS-GLI-00005-000", "BraTS-GLI-00006-000"]
    plan: dict[str, list[tuple[str, str]]] = plan_split(main, additional, train_num=3, test_num=1, val_num=1)

    assert plan["train"] == [("main", "BraTS-GLI-00003-000"),
                             ("additional", "BraTS-GLI-00004-000"),
                             ("additional", "BraTS-GLI-00005-000")]


def test_plan_split_is_independent_of_listing_order() -> None:
    cases: list[str] = [f"BraTS-GLI-{case_number:05d}-000" for case_number in range(8)]
    assert plan_split(cases, None, 8, 2, 2) == plan_split(list(reversed(cases)), None, 8, 2, 2)
