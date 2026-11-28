# FAF_UNet

FAF_UNet is a medical image segmentation project based on the nnU-Net v2 framework. It integrates the FAF_UNet architecture with FCVC, V-CEG, and ASAC modules and retains the nnU-Net workflows for dataset validation, experiment planning, preprocessing, training, inference, evaluation, postprocessing, and model sharing.

See [UPSTREAM.md](UPSTREAM.md) for the framework source and version, and [the original nnU-Net README](documentation/nnUNet_UPSTREAM_README.md) for upstream documentation.

## Project structure

```text
FAF_UNet/
|-- nnunetv2/                         # nnU-Net framework package
|   |-- network_architecture/FAF_UNet.py
|   |-- training/nnUNetTrainer/nnUNetTrainerFAF_UNet.py
|   |-- experiment_planning/
|   |-- preprocessing/
|   |-- inference/
|   |-- evaluation/
|   `-- ...
|-- FAFUNetFrame/
|   |-- nnUNet_raw/                   # Raw dataset placeholders
|   |-- nnUNet_preprocessed/          # Preprocessed dataset placeholders
|   `-- nnUNet_results/               # Training result placeholders
|-- dynamic_network_architectures_main/ # Local architecture source
|-- documentation/                    # Upstream nnU-Net documentation
|-- pyproject.toml
|-- requirements.txt
|-- setup.py
`-- LICENSE
```

## Dataset directories

Each of the three data directories under `FAFUNetFrame/` contains the following six dataset folders. Each dataset folder contains only a `.gitkeep` placeholder. No images, labels, model weights, training results, or dataset metadata are included.

| Dataset | Original MSD task | nnU-Net v2 directory |
| --- | --- | --- |
| BrainTumour | Task01_BrainTumour | Dataset001_BrainTumour |
| Liver | Task03_Liver | Dataset003_Liver |
| Hippocampus | Task04_Hippocampus | Dataset004_Hippocampus |
| Pancreas | Task07_Pancreas | Dataset007_Pancreas |
| Colon | Task10_Colon | Dataset010_Colon |
| KiTS19 | Not part of MSD | Dataset040_KiTS |

All three data directories use the nnU-Net v2 naming convention `DatasetXXX_Name`, with three-digit dataset IDs. The five MSD datasets retain their original task IDs. KiTS19 uses ID 040, following the original nnU-Net KiTS conversion script.

Original MSD downloads use `TaskXX_Name` directories and must be converted to the nnU-Net v2 format before use in `nnUNet_raw`.

Naming references: [nnU-Net dataset format](https://github.com/MIC-DKFZ/nnUNet/blob/master/documentation/dataset_format.md), [MSD task list](https://medicaldecathlon.com/dataaws/), and [the original nnU-Net KiTS conversion script](https://github.com/MIC-DKFZ/nnUNet/blob/nnunetv1/nnunet/dataset_conversion/Task040_KiTS.py).

## Installation

Python 3.10 or later is required. Install a PyTorch build appropriate for your CUDA version and driver, then install this project in a separate virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
```

The distribution name is `FAF_UNet`. The internal Python package remains `nnunetv2` for compatibility with upstream commands and checkpoints. Use a separate environment to avoid conflicts with other nnU-Net installations.

## Data paths

Run the following commands from the project root in PowerShell:

```powershell
$env:nnUNet_raw = Join-Path (Get-Location).Path 'FAFUNetFrame/nnUNet_raw'
$env:nnUNet_preprocessed = Join-Path (Get-Location).Path 'FAFUNetFrame/nnUNet_preprocessed'
$env:nnUNet_results = Join-Path (Get-Location).Path 'FAFUNetFrame/nnUNet_results'
```

For Linux or macOS, run these commands from the project root:

```bash
export nnUNet_raw="$PWD/FAFUNetFrame/nnUNet_raw"
export nnUNet_preprocessed="$PWD/FAFUNetFrame/nnUNet_preprocessed"
export nnUNet_results="$PWD/FAFUNetFrame/nnUNet_results"
```

These environment variables apply to the current shell session. Set them again in each new terminal session.

## Dataset format

The following structure illustrates a prepared dataset; no example data are included:

```text
FAFUNetFrame/nnUNet_raw/Dataset001_BrainTumour/
|-- imagesTr/       # For example, case001_0000.nii.gz
|-- labelsTr/       # For example, case001.nii.gz
|-- imagesTs/       # Optional test images
`-- dataset.json    # Channels, labels, training case count, and file extension
```

See [the dataset format documentation](documentation/dataset_format.md) for the complete requirements.

## Usage

Prepare a real dataset and configure the data paths before running these commands. The examples use dataset ID 1:

```powershell
# Create default PlainConv plans using the nnUNetPlans identifier.
nnUNetv2_plan_and_preprocess -d 1 -pl ExperimentPlanner --verify_dataset_integrity

# Train FAF_UNet in the 3D full-resolution configuration, fold 0.
# Replace 3d_fullres with 2d for the 2D configuration.
nnUNetv2_train 1 3d_fullres 0 -tr nnUNetTrainerFAF_UNet

# Train the original nnU-Net baseline in a separate trainer output directory.
nnUNetv2_train 1 3d_fullres 0 -tr nnUNetTrainer

# Run FAF_UNet inference after replacing the input and output paths.
nnUNetv2_predict -i PATH_TO_IMAGES -o PATH_TO_OUTPUT -d 1 -c 3d_fullres -f 0 -tr nnUNetTrainerFAF_UNet
```

FAF_UNet results for this example are written to:

```text
FAFUNetFrame/nnUNet_results/Dataset001_BrainTumour/nnUNetTrainerFAF_UNet__nnUNetPlans__3d_fullres/fold_0/
```

Run folds 0 through 4 separately for five-fold cross-validation. The commands above run fold 0 only.

## Architecture integration

- Network class: `nnunetv2.network_architecture.FAF_UNet.FAF_UNet`.
- V-CEG uses the valid Python identifier `V_CEG`.
- The custom trainer uses the `plans_manager` and `configuration_manager` interface. Training and inference construct the network through the same entry point.
- Use PlainConv plans generated by the default `ExperimentPlanner`. ResidualEncoder and ResEnc plans are not directly supported.
- The network retains FCVC `pooling_r=4`, V-CEG `reduction=16`, and the original ASAC computation. Each stage requires at least 16 channels, encoder feature edges of at least 4 for FCVC pooling, and at least two decoder convolutions per stage. The trainer checks these conditions. Thin 3D datasets may require patch or stage adjustments.
- Default planning estimates memory using the upstream PlainConv architecture. FAF_UNet may use more memory, requiring a smaller batch size on the target device.
- Renamed module attributes change some `state_dict` keys. Existing checkpoints require corresponding key conversion before loading.

## Validation status

Runtime forward propagation, training, and inference have not yet been validated. Validate the network in the target training environment before starting an experiment.

## License and attribution

The upstream nnU-Net source retains its Apache-2.0 license and author notices. Follow the upstream citation requirements when using the framework in publications. See [LICENSE](LICENSE) and [UPSTREAM.md](UPSTREAM.md) for details.
