"""Inspect basic naming and image/label pairing in a prepared NIfTI dataset."""
import argparse
import json
from pathlib import Path
import re


def inspect(folder):
    if not folder.is_dir():
        raise ValueError(f'Dataset directory does not exist: {folder}')
    if not re.fullmatch(r'Dataset[0-9]{3}_[A-Za-z0-9_]+', folder.name):
        raise ValueError('Expected a DatasetXXX_Name directory.')
    images = sorted((folder / 'imagesTr').glob('*.nii.gz'))
    labels = sorted((folder / 'labelsTr').glob('*.nii.gz'))
    image_cases = set()
    invalid = []
    for image in images:
        match = re.fullmatch(r'(.+)_([0-9]{4})\.nii\.gz', image.name)
        if match:
            image_cases.add(match.group(1))
        else:
            invalid.append(image.name)
    label_cases = {p.name[:-7] for p in labels}
    return {
        'dataset': folder.name,
        'empty': not images and not labels,
        'training_image_files': len(images),
        'training_label_files': len(labels),
        'dataset_json_present': (folder / 'dataset.json').is_file(),
        'invalid_image_names': invalid,
        'images_without_labels': sorted(image_cases - label_cases),
        'labels_without_images': sorted(label_cases - image_cases),
        'scope': 'File naming and pairing only; not full dataset validation.',
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', type=Path)
    args = parser.parse_args()
    try:
        report = inspect(args.dataset)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))
    if report['empty'] or not report['dataset_json_present'] or any(
        report[key] for key in ['invalid_image_names', 'images_without_labels', 'labels_without_images']
    ):
        raise SystemExit(1)
