# Does 8-bit compression hurt new regions most? Insect camera traps (AMI-Traps)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ashhar-Hussain/ami-edge-shift/blob/main/notebooks/ami_edge_shift.ipynb)

Automated insect camera traps may have to run their classifiers on small devices, and the insects change from region to region. My [J2 study](https://github.com/Ashhar-Hussain/TinyMWAMNet) found that post-training 8-bit quantization of a tiny wildfire detector was almost free in-domain but cost up to 5.8 points under distribution shift. This project asks the same question for biodiversity monitoring, on the expert-labelled insect crops of [AMI-Traps](https://zenodo.org/records/11358689) (Jain et al., ECCV 2024): 51,210 crops from North-Eastern America, Western Europe and Central America.

## Questions

1. How much accuracy does post-training INT8 quantization cost in the training region, and how much in regions the model never saw?
2. Which predictions flip after quantization, and are the flips concentrated in rare classes?
3. Does the maximum softmax probability still flag insects from families never trained on (open set) after compression?

## Setup

Both tasks train only on North-Eastern America: moth or not (tested in the held-out 20% of the training region, in Western Europe and in Central America), and moth family (9 families with at least 70 training crops; tested in the training region and in Western Europe, with other families as unknowns). Model: MobileNetV2 with ImageNet weights (torchvision's quantizable version), fine-tuned at 128 x 128 for 8 epochs, three seeds. Quantization: post-training static INT8 (x86 backend), calibrated on 1,536 training crops. Metrics: accuracy, balanced accuracy, paired bootstrap intervals for the INT8 minus FP32 difference, flip rate, McNemar's exact test, per-class recall change against class frequency, and open-set AUROC.

The [notebook](notebooks/ami_edge_shift.ipynb) downloads only the crops (about 200 MB, one range request into the 14.4 GB archive) and runs end to end on a free Colab GPU.

## Results

Running; this section will hold the tables and figures.

## Data and licence

AMI-Traps: J. Jain et al., "Insect Identification in the Wild: The AMI Dataset", ECCV 2024; data on [Zenodo](https://zenodo.org/records/11358689), MIT licence. Code in this repository: MIT.
