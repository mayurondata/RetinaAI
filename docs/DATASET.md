# Dataset and data preparation

## Source

Drishti-GS is the retinal image dataset used for this project. The original dataset publication is Sivaswamy et al., [Drishti-GS: Retinal image dataset for optic nerve head (ONH) segmentation](https://doi.org/10.1109/ISBI.2014.6867807), IEEE ISBI 2014.

| Partition | Images | Role |
|---|---:|---|
| Training | 40 | Learn model parameters |
| Validation | 10 | Checkpoint selection, postprocessing experiments and exploratory CDR threshold development |
| Held-out test | 51 | Final historical research evaluation |
| Total | 101 | Dataset used in the experiment |

The original 50-image training partition was divided using an 80/20 class-stratified split with random state 42. The notebook asserts disjoint image IDs across all three partitions. The held-out test partition includes 38 glaucoma-labeled and 13 normal-labeled images. These are dataset labels, not predictions or independently adjudicated diagnoses by RetinaAI.

## Ground-truth construction

The finalized notebook reads OD and OC expert SoftMap annotations in grayscale, converts each into a binary mask by thresholding intensities above 127, and rejects missing, ambiguous or empty annotations. The same ROI transform is applied to both masks; nearest-neighbor interpolation preserves binary targets. The training data loader also checks binary mask values and cup containment.

Ground-truth coordinates and annotations are only used to prepare supervised targets or evaluate predictions. The optical nerve head localization heuristic for inference takes the image alone. The full test evaluator calculates ground-truth overlap and ROI coverage after obtaining predictions.

## Training augmentation and preprocessing

The finalized augmentation includes horizontal flips (p=0.5), rotations up to 15 degrees (p=0.5), random brightness and contrast changes up to 0.15 (p=0.4), and joint geometric transformations for images and both masks. Masks use nearest-neighbor interpolation. Validation and test images do not receive random augmentation. Frozen preprocessing otherwise uses a 700-pixel crop, 512-pixel model input, CLAHE and ImageNet normalization.

See [ARCHITECTURE.md](ARCHITECTURE.md) for the input and reconstruction pipeline, and [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the local artifact requirements.

## Data handling

Raw images, ground-truth masks, split identifiers and per-image validation/test predictions remain local. An optional demo image is only to be provided if authorized. Aggregate results are documented separately from individual records.

The project does not establish permission to redistribute the dataset, derivative records or model weights. Review the actual use and redistribution terms before publishing any research assets. Only authorized, de-identified research images should be uploaded, and the software is not clinically validated or a claim of privacy-regulatory compliance.

## Limitations

The small training and validation partitions limit the generality of conclusions. A single held-out dataset does not demonstrate performance across devices, acquisition settings, image quality or populations. External validation remains planned.
