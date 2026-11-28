# FAF_UNet

Preliminary architecture preview for FAF_UNet, based on nnU-Net v2.

## Release scope

This release exposes the main network topology, encoder and decoder construction,
skip-feature connections, deep-supervision output handling, ordinary convolution
wrappers, and a custom nnU-Net trainer adapter.

The internal implementations of FCVC, V-CEG, and ASAC are not included.
Their constructors explicitly raise NotImplementedError. The repository cannot
train FAF_UNet, run FAF_UNet inference, or reproduce the manuscript results in its
current form. It allows inspection of the overall topology and framework integration,
but not the mathematical implementations of the proposed core modules.
Experiment-specific splits, configurations and checkpoints are also not included.

## Files

```text
faf_unet/
  network.py                 Main network entry point
  encoder.py                 Multiscale FCVC encoder
  decoder.py                 Decoder and segmentation outputs
  conv_blocks.py             Ordinary convolution wrapper
  encoder_blocks.py          FCVC encoder blocks
  decoder_blocks.py          ASAC decoder blocks
  modules.py                 Explicit interfaces for the omitted core modules
trainers/
  nnUNetTrainerFAF_UNet.py    nnU-Net network-construction adapter
docs/
  ARCHITECTURE.md             Network data flow and module placement
  RELEASE_SCOPE.md            Included and omitted implementation details
tools/
  inspect_dataset.py          Basic NIfTI filename and label-pair inspection
FAFUNetFrame/
  nnUNet_raw/                Empty dataset placeholders
  nnUNet_preprocessed/       Empty preprocessing placeholders
  nnUNet_results/            Empty result placeholders
pyproject.toml               Package and dependency configuration
requirements.txt            Editable installation entry
CODE_AVAILABILITY.md         Availability statement for this partial release
```

## Installation and trainer discovery

Python 3.10 or later is required. Install a suitable PyTorch build for the target
hardware, then run `python -m pip install -e .` from the repository root.
The reference dependency is nnunetv2==2.8.1; it is not a verified experiment lockfile.

The adapter is kept outside the installed nnunetv2 package. To make it discoverable
by the reference framework, set the following variable from the repository root:

```powershell
$env:nnUNet_extTrainer = Join-Path (Get-Location).Path 'trainers'
```

Linux/macOS: `export nnUNet_extTrainer="$PWD/trainers"`.
Trainer discovery does not supply the omitted core modules; network construction
will stop with NotImplementedError.

## Data paths

```powershell
$env:nnUNet_raw = Join-Path (Get-Location).Path 'FAFUNetFrame/nnUNet_raw'
$env:nnUNet_preprocessed = Join-Path (Get-Location).Path 'FAFUNetFrame/nnUNet_preprocessed'
$env:nnUNet_results = Join-Path (Get-Location).Path 'FAFUNetFrame/nnUNet_results'
```

Each root contains Dataset001_BrainTumour, Dataset003_Liver,
Dataset004_Hippocampus, Dataset007_Pancreas, Dataset010_Colon and Dataset040_KiTS.
These folders contain only .gitkeep files. No dataset metadata or image data are supplied.

After preparing real data, inspect basic NIfTI naming and label pairing with:

```bash
python tools/inspect_dataset.py FAFUNetFrame/nnUNet_raw/Dataset003_Liver
```

This utility is independent of the network. Empty placeholders return a nonzero
exit status. It does not validate image geometry, channel completeness or label semantics.

## Attribution

The architecture preview and trainer adapter are derived from the local FAF_UNet
project. See UPSTREAM.md and LICENSE for the underlying nnU-Net framework provenance.
This partial release has not been validated through end-to-end training or inference.
