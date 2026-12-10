from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import SimpleITK as sitk

from segmentation.data.preprocessing.filter_raw import filter_damaged_photos
from segmentation.data.preprocessing.filter_slices import (
    filter_all_black_photos,
    filter_data_black,
    filter_no_tumor_photos,
    filter_photos_without_tumor_by_percentage,
)
from segmentation.data.preprocessing.io import (
    get_all_file_types,
    get_file_from_modality,
    get_file_modality,
)
from segmentation.data.preprocessing.nifti_to_slices import (
    load_modalities,
    prepare_dataset,
    process_patient,
    save_slices,
)
from segmentation.data.preprocessing.samples import create_samples
from segmentation.data.preprocessing.split import patient_id, plan_split, split_dataset
from segmentation.data.stats import percent_bucket, print_data_stats

def write_brats_case(case_dir: Path, case_id: str = "BraTS-GLI-00001-000",
                     with_seg: bool = True, scale: float = 1.0) -> dict[str, np.ndarray]:
    """
    Write a tiny BraTS-style case (depth 3, height 5, width 6) with the four modalities
    t1c, t1n, t2f, t2w and optionally a segmentation; returns the volumes as (D, H, W) arrays.
    """
    case_dir.mkdir(parents=True, exist_ok=True)
    volumes: dict[str, np.ndarray] = {}
    for modality_index, modality in enumerate(["t1c", "t1n", "t2f", "t2w"]):
        volume: np.ndarray = (np.random.rand(3, 5, 6) * 100 * scale + modality_index * 1000).astype(np.float32)
        sitk.WriteImage(sitk.GetImageFromArray(volume), str(case_dir / f"{case_id}-{modality}.nii.gz"))
        volumes[modality] = volume
    if with_seg:
        segmentation: np.ndarray = np.random.randint(0, 4, (3, 5, 6)).astype(np.uint8)
        sitk.WriteImage(sitk.GetImageFromArray(segmentation), str(case_dir / f"{case_id}-seg.nii.gz"))
        volumes["seg"] = segmentation
    return volumes


@pytest.mark.parametrize(
    "filename, modality",
    [("BraTS-GLI-00000-000-t1n.nii.gz", "t1n"), ("subject-123-seg.nii", "seg"),
     ("BraTS-GLI-00000-000-t2f.nii.gz", "t2f")],
)
def test_get_file_modality(filename: str, modality: str) -> None:
    assert get_file_modality(filename) == modality


def test_get_file_from_modality(tmp_path: Path) -> None:
    write_brats_case(tmp_path)
    assert get_file_from_modality(tmp_path, "t2w").name == "BraTS-GLI-00001-000-t2w.nii.gz"


def test_get_file_from_modality_missing_modality_raises(tmp_path: Path) -> None:
    write_brats_case(tmp_path, with_seg=False)
    with pytest.raises(ValueError, match="seg"):
        get_file_from_modality(tmp_path, "seg")


def test_get_file_from_modality_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        get_file_from_modality(tmp_path / "nope", "t1n")


def test_get_all_file_types_is_sorted_and_recursive(tmp_path: Path) -> None:
    write_brats_case(tmp_path / "train" / "a")
    write_brats_case(tmp_path / "val" / "b", with_seg=False)
    (tmp_path / "train" / "a" / "notes-readme.txt").write_text("ignored")
    assert get_all_file_types(str(tmp_path)) == ["seg", "t1c", "t1n", "t2f", "t2w"]


def test_load_modalities_stacks_channels_in_sorted_order(tmp_path: Path) -> None:
    volumes: dict[str, np.ndarray] = write_brats_case(tmp_path)
    images, mask = load_modalities(tmp_path)

    assert images.shape == (4, 5, 6, 3) and images.dtype == np.float32
    assert mask.shape == (5, 6, 3) and mask.dtype == np.uint8
    for channel, modality in enumerate(["t1c", "t1n", "t2f", "t2w"]):
        np.testing.assert_allclose(images[channel, :, :, 1], volumes[modality][1])
    np.testing.assert_array_equal(mask[:, :, 2], volumes["seg"][2])


def test_load_modalities_without_segmentation(tmp_path: Path) -> None:
    write_brats_case(tmp_path, with_seg=False)
    images, mask = load_modalities(tmp_path)
    assert images.shape[0] == 4 and mask is None


def test_process_patient_writes_one_file_pair_per_slice(tmp_path: Path) -> None:
    volumes: dict[str, np.ndarray] = write_brats_case(tmp_path / "raw" / "17")
    process_patient(tmp_path / "raw" / "17", tmp_path / "out")

    output_dir: Path = tmp_path / "out" / "17"
    assert sorted(path.name for path in output_dir.iterdir()) == [
        "mask_000.npy", "mask_001.npy", "mask_002.npy",
        "slice_000.npy", "slice_001.npy", "slice_002.npy",
    ]
    image: np.ndarray = np.load(output_dir / "slice_001.npy")
    mask: np.ndarray = np.load(output_dir / "mask_001.npy")
    assert image.shape == (4, 5, 6) and mask.shape == (1, 5, 6)
    np.testing.assert_allclose(image[2], volumes["t2f"][1])
    np.testing.assert_array_equal(mask[0], volumes["seg"][1])


def test_save_slices_rejects_mismatched_mask(tmp_path: Path) -> None:
    images: np.ndarray = np.zeros((4, 5, 6, 3), dtype=np.float32)
    mask: np.ndarray = np.zeros((5, 6, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="does not match"):
        save_slices(images, mask, tmp_path)


def test_prepare_dataset_processes_every_split(tmp_path: Path) -> None:
    write_brats_case(tmp_path / "raw" / "train" / "0")
    write_brats_case(tmp_path / "raw" / "test" / "1")
    prepare_dataset(str(tmp_path / "raw"), str(tmp_path / "processed"))

    assert len(list((tmp_path / "processed" / "train" / "0").glob("slice_*.npy"))) == 3
    assert len(list((tmp_path / "processed" / "test" / "1").glob("mask_*.npy"))) == 3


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


@pytest.mark.parametrize(
    "name, expected",
    [("BraTS-GLI-00000-000", "BraTS-GLI-00000"), ("BraTS-GLI-00000-001", "BraTS-GLI-00000"),
     ("case7", "case7")],
)
def test_patient_id(name: str, expected: str) -> None:
    assert patient_id(name) == expected


def test_plan_split_keeps_all_timepoints_of_a_patient_together() -> None:
    cases: list[str] = ["BraTS-GLI-00001-000", "BraTS-GLI-00001-001", "BraTS-GLI-00002-000",
             "BraTS-GLI-00002-001", "BraTS-GLI-00002-002", "BraTS-GLI-00003-000"]
    plan: dict[str, list[tuple[str, str]]] = plan_split(cases, None, train_num=10, test_num=1, val_num=1)

    assert [case for _source, case in plan["test"]] == ["BraTS-GLI-00001-000", "BraTS-GLI-00001-001"]
    assert [case for _source, case in plan["val"]] == ["BraTS-GLI-00002-000", "BraTS-GLI-00002-001",
                                                       "BraTS-GLI-00002-002"]
    assert [case for _source, case in plan["train"]] == ["BraTS-GLI-00003-000"]


def test_plan_split_skips_additional_cases_of_held_out_patients() -> None:
    main: Path = ["BraTS-GLI-00001-000", "BraTS-GLI-00002-000", "BraTS-GLI-00003-000"]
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


def test_filter_damaged_photos_dry_run_keeps_folders(tmp_path: Path) -> None:
    write_brats_case(tmp_path / "train" / "bad", scale=1000)
    filter_damaged_photos(str(tmp_path), threshold_p99=5000, dry_run=True)
    assert (tmp_path / "train" / "bad").exists()


def test_filter_damaged_photos_removes_only_suspicious_folders(tmp_path: Path) -> None:
    write_brats_case(tmp_path / "train" / "good")  # p99 ~ 3100
    write_brats_case(tmp_path / "train" / "bad", scale=1000)  # p99 ~ 100000
    filter_damaged_photos(str(tmp_path), threshold_p99=5000, dry_run=False)

    assert (tmp_path / "train" / "good").exists()
    assert not (tmp_path / "train" / "bad").exists()


def write_slice(patient: Path, slice_index: int, brain_fraction: float, tumor: bool = False) -> None:
    """Write a 10x10 slice whose first `brain_fraction` of pixels are brain, plus its mask."""
    patient.mkdir(parents=True, exist_ok=True)
    image: np.ndarray = np.zeros((4, 10, 10), dtype=np.float32)
    brain_pixel_count: int = int(round(brain_fraction * 100))
    image.reshape(4, -1)[:, :brain_pixel_count] = 1.0
    mask: np.ndarray = np.zeros((1, 10, 10), dtype=np.uint8)
    if tumor:
        mask[0, 0, 0] = 2
    np.save(patient / f"slice_{slice_index:03d}.npy", image)
    np.save(patient / f"mask_{slice_index:03d}.npy", mask)


def remaining_slices(patient: Path) -> list[int]:
    """Indices of the slices still on disk."""
    return sorted(int(path.stem.split("_")[1]) for path in patient.glob("slice_*.npy"))


def test_filter_all_black_keeps_exactly_one_black_slice(tmp_path: Path) -> None:
    for slice_index in range(4):
        write_slice(tmp_path, slice_index, brain_fraction=0.0)
    write_slice(tmp_path, 4, brain_fraction=0.5)

    assert filter_all_black_photos(tmp_path) == 3
    assert remaining_slices(tmp_path) == [0, 4]
    assert sorted(path.name for path in tmp_path.glob("mask_*.npy")) == ["mask_000.npy", "mask_004.npy"]


def test_filter_all_black_with_single_black_slice_removes_nothing(tmp_path: Path) -> None:
    write_slice(tmp_path, 0, brain_fraction=0.0)
    write_slice(tmp_path, 1, brain_fraction=0.3)
    assert filter_all_black_photos(tmp_path) == 0


def test_filter_data_black_runs_on_every_patient(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for patient in ("a", "b"):
        for slice_index in range(3):
            write_slice(tmp_path / patient, slice_index, brain_fraction=0.0)
    filter_data_black(tmp_path)

    assert remaining_slices(tmp_path / "a") == [0] and remaining_slices(tmp_path / "b") == [0]
    assert "Removed 4 black photos" in capsys.readouterr().out


def test_tumor_filter_never_removes_tumor_slices(tmp_path: Path) -> None:
    for slice_index in range(5):
        write_slice(tmp_path, slice_index, brain_fraction=0.05, tumor=True)
    removed: int = filter_photos_without_tumor_by_percentage(tmp_path, {(0, 100): 0.0})
    assert removed == 0 and remaining_slices(tmp_path) == list(range(5))


def test_tumor_filter_applies_keep_ratio_per_brain_size_bin(tmp_path: Path) -> None:
    for slice_index in range(4):  # small brain area (3%) -> bin (0, 5], keep 50%
        write_slice(tmp_path, slice_index, brain_fraction=0.03)
    for slice_index in range(4, 8):  # large brain area (60%) -> bin (50, 100], keep all
        write_slice(tmp_path, slice_index, brain_fraction=0.6)

    removed: int = filter_photos_without_tumor_by_percentage(tmp_path, {(0, 5): 0.5, (50, 100): 1.0})

    remaining: list[int] = remaining_slices(tmp_path)
    assert removed == 2
    assert len([index for index in remaining if index < 4]) == 2
    assert [index for index in remaining if index >= 4] == [4, 5, 6, 7]


def test_create_samples_copies_random_patients(
    processed_split: Path,
    make_patient: Callable[..., Path],
    tmp_path: Path,
) -> None:
    for patient_number in range(2, 6):
        make_patient(processed_split / str(patient_number), slice_count=1)
    create_samples(str(processed_split), number_of_samples=3, sample_path=str(tmp_path / "s"))

    copied: list[Path] = list((tmp_path / "s").iterdir())
    assert len(copied) == 3
    for patient in copied:
        original: Path = processed_split / patient.name
        assert sorted(path.name for path in patient.iterdir()) == sorted(path.name for path in original.iterdir())


def test_print_data_stats_reports_counts(
    tmp_path: Path,
    make_patient: Callable[..., Path],
    capsys: pytest.CaptureFixture[str],
) -> None:
    make_patient(tmp_path / "train" / "0", slice_count=3)
    make_patient(tmp_path / "train" / "1", slice_count=2)
    make_patient(tmp_path / "val" / "2", slice_count=1)
    (tmp_path / "test").mkdir()

    print_data_stats(str(tmp_path))
    output: str = capsys.readouterr().out
    train_section: str = output.split("TRAIN")[1].split("VAL")[0]
    assert "Number of patients:    2" in train_section
    assert "Number of slices:    5" in train_section


def test_print_data_stats_missing_dir_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        print_data_stats(str(tmp_path / "nope"))


@pytest.mark.parametrize("fraction, bucket", [(0.0, None), (0.03, "0-5%"), (0.12, "10-15%"), (1.0, None)])
def test_percent_bucket(fraction: float, bucket: str | None) -> None:
    assert percent_bucket(fraction) == bucket


def test_filter_no_tumor_photos_runs_on_every_patient(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    for patient in ("a", "b"):
        for slice_index in range(2):
            write_slice(tmp_path / patient, slice_index, brain_fraction=0.5)
    filter_no_tumor_photos(tmp_path, {(0, 100): 0.0})

    assert remaining_slices(tmp_path / "a") == [] and remaining_slices(tmp_path / "b") == []
    assert "Removed 4 tumor-free photos" in capsys.readouterr().out
