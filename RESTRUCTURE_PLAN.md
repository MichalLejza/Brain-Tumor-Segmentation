# Restructure plan for `src/segmentation`

How to edit this file:

- Change any file or folder name directly in the tree.
- Keep the text after `#`. It says what goes into the file, so a renamed file can still be matched.
- To move something, move its line, or move a function name to another line.
- Write any other remarks under "Notes" at the bottom.

`__init__.py` files are not listed. Every package gets one that re-exports its public names.

## Structure

```
src/segmentation/
├── brats/
│   ├── tumor_labels.py                  # brats_regions, class colors
│   ├── mri_modalities.py                # modality_names, FLAIR channel
│   └── name_parsing.py                  # patient_id, get_file_modality
│
├── config/
│   ├── schema.py                        # config dataclasses
│   ├── errors.py                        # ConfigError and its subclasses, ConfigIssue
│   ├── yaml_parser.py                   # load_config, build_config, parse_*
│   └── value_checks.py                  # require_*
│
├── data/
│   ├── loading/
│   │   ├── slice_mask_pairs.py          # find and load slice/mask pairs of a patient
│   │   ├── dataset_indexer.py           # DatasetIndexer
│   │   ├── medical_dataset.py           # MedicalDataset
│   │   └── datahandler.py               # DataHandler
│   ├── transforms/
│   │   ├── augmentations.py             # ToTensor, Resize, Normalize and all other augmentations.
│   │   └── pipeline.py                  # build_transform, Transforms
│   └── preprocessing/
│       ├── split.py                     # plan_split, split_dataset
│       ├── damaged_scan_filter.py       # filter_damaged_photos and its helpers
│       ├── nifti_reader.py              # read_volume, get_file_from_modality, get_all_file_types
│       ├── nifti_to_slices.py           # load_modalities, save_slices, process_patient, prepare_dataset
│       ├── filter_slices.py             # filter_data_black, filter_no_tumor_photos and their helpers
│       ├── samples.py                   # create_samples
│       └── dataset_statistics.py        # collect_split_stats, print_data_stats
│
├── models/
│   ├── model_builder.py                 # build_model, load_model
│   └── unet/
│       ├── layers.py                    # build_normalization, build_activation
│       ├── conv_blocks.py               # ConvBlock, DownBlock, UpBlock, MiddleBlock
│       ├── encoder.py                   # Encoder
│       ├── decoder.py                   # Decoder
│       ├── weight_init.py               # initialize_layer, initialize_weights
│       └── unet.py                      # UNet
│
├── metrics/
│   ├── pixel_metrics.py                 # dice_score, iou_score, precision, recall, specificity
│   ├── hausdorff_distance.py            # hd95, surface_distances
│   ├── tumor_region_dice.py             # brats_region_dice
│   └── metric_builder.py                # get_metric, build_metrics
│
├── training/
│   ├── losses/
│   │   ├── dice.py                      # DiceLoss
│   │   ├── focal.py                     # FocalLoss
│   │   ├── combined.py                  # CombinedLoss
│   │   └── loss_builder.py              # build_loss
│   ├── optimization/
│   │   ├── optimizer_builder.py         # build_optimizer
│   │   └── scheduler_builder.py         # build_scheduler
│   ├── loop/
│   │   ├── fit_and_resume.py            # fit, resume_fit, run_epochs, best score helpers
│   │   ├── one_epoch.py                 # train_one_epoch, validate_one_epoch, optimization_step
│   │   └── metric_averaging.py          # create_metric_totals, add_batch_metrics, average_metrics
│   └── experiment/
│       ├── experiment_files.py          # create_experiment_dir, save_*, load_latest_checkpoint
│       └── training_history.py          # load_data (reads the saved metrics JSON files)
│
├── inference/
│   ├── predictor.py                     # Predictor: predict, predict_patient
│   ├── patient_evaluation.py            # evaluate_patients
│   └── mask_overlay.py                  # overlay_mask
│
└── visualization/
    ├── training_curves.py               # plot, plot_train_val_side_by_side, plot_run_comparison
    ├── slice_viewer.py                  # show_*
    ├── slice_export.py                  # save_slice_mask_images, save_slice_overview_grids, visualize_series
    └── model_comparison_grid.py         # make_grid_figure_from_npy_folder
```

`tests/` will mirror this layout.

## Code changes that come with the move

- `SegmentationInference` becomes `Predictor(model, transforms, device)` and receives a model that is already loaded.
- `evaluate_patients`, `overlay_mask` and `visualize_series` become functions instead of methods.
- `load_model` replaces `UNet.load_from_path`.
- `load_slice_pair` replaces `load_figure`. It picks a slice by its number, not by its position in the folder.
- Old import paths stop working. There are no compatibility shims.
- `state_dict` keys and input preprocessing stay the same, so the trained weights keep loading.
- `README.md` and `CLAUDE.md` are updated to match.

## Notes

