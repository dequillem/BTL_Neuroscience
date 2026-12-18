# BTL Neuroscience - Public Assets

This package contains public model weights, standard-space
templates, scripts and reproducibility metadata.

## Contents

- MNI152NLin2009cSym T1w template and brain mask.
- MedicalNet ResNet-18 pretrained checkpoint.
- FreeSurfer SynthStrip script and pretrained model.
- Template and SynthStrip manifests.
- Candidate preprocessing configuration.

## Important

- No ADNI participant-level data is included.
- The crop configuration is a candidate, not a finalized protocol.
- SynthStrip assets were tested in a Linux Python 3.10.18 environment.
- Windows native execution of SynthStrip is not guaranteed.
- MedicalNet checkpoint was tested with the official source commit
  recorded in preprocessing_config.json.

## Integrity

Verify files using SHA256SUMS.txt before use.
