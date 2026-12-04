# Does 8-bit compression hurt new regions most? Insect camera traps (AMI-Traps)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Ashhar-Hussain/ami-edge-shift/blob/main/notebooks/ami_edge_shift.ipynb)

Automated insect camera traps may have to run their classifiers on small devices, and the insects change from region to region. My [TinyMWAMNet](https://github.com/Ashhar-Hussain/TinyMWAMNet) study found that post-training 8-bit quantization of a tiny wildfire detector was almost free in-domain but cost up to 5.8 points under distribution shift. This project asks the same question for biodiversity monitoring, on the expert-labelled insect crops of [AMI-Traps](https://zenodo.org/records/11358689) (Jain et al., ECCV 2024): 51,210 crops from North-Eastern America, Western Europe and Central America.

## Main findings

1. **INT8 is nearly free in the training region, but not elsewhere.** For the two stable seeds, post-training INT8 quantization changed 0.5% of moth-or-not predictions in the training region (North-Eastern America), but 1.6 to 3.1% in Western Europe and Central America. For moth families it changed 1.0 to 3.1% in the training region and 7.3 to 18.4% in Western Europe: 3 to 9 times more outside the training region.
2. **Accuracy hides the churn.** In Western Europe, moth-or-not accuracy even rose after quantization (89.1 to 91.7% and 90.9 to 92.0%), while hundreds of crops changed class. For families, Western European accuracy fell by 1.2 to 5.9 points.
3. **Post-training quantization can collapse.** With the same recipe and calibration data, the seed-1 moth-or-not model lost 13 points in the training region (97.7 to 84.6%) and 44 points in Central America (81.6 to 37.1%). One seed is not enough to call a compressed model safe.
4. **Rare families pay first.** In the training region, recall losses concentrated in rare families (in one seed Pyralidae lost 41 points and Noctuidae 16; Spearman correlation between training frequency and recall change 0.15 to 0.72 across seeds).
5. **The region shift itself dominates, and it blinds open-set detection.** Before any compression, family accuracy falls from about 94% in the training region to about 60% in Western Europe. The maximum softmax probability separates known from unknown families with AUROC about 0.82 in the training region but about 0.50 (chance) in Western Europe, with or without INT8.
6. **What compression buys:** a 3.5 times smaller model (9.1 to 2.6 MB) that runs about 6 times faster on a CPU (4.4 to 0.7 ms per crop).

![Flip rates after INT8 quantization](assets/flip_rates.png)

## Results by seed

Accuracy in %, FP32 then INT8; flip rate = share of crops whose predicted class changes after quantization. 95% bootstrap intervals, McNemar tests and per-class numbers are in [`results/ami_results.json`](results/ami_results.json).

| Task and test set | Crops | FP32 accuracy (seeds 0 / 1 / 2) | INT8 accuracy (seeds 0 / 1 / 2) | Flip rate, % (seeds 0 / 1 / 2) |
|---|---|---|---|---|
| Moth or not, training region (held-out 20%) | 5,335 | 97.5 / 97.7 / 97.7 | 97.3 / **84.6** / 97.6 | 0.5 / **14.7** / 0.6 |
| Moth or not, Western Europe | 23,280 | 89.1 / 92.2 / 90.9 | 91.7 / **84.7** / 92.0 | 3.1 / **13.0** / 2.3 |
| Moth or not, Central America | 1,252 | 83.5 / 81.6 / 85.9 | 83.1 / **37.1** / 86.0 | 2.8 / **51.5** / 1.6 |
| Family, training region (held-out 20%) | 1,346 | 94.0 / 94.1 / 94.2 | 92.6 / 94.5 / 93.7 | 3.1 / 1.0 / 1.5 |
| Family, Western Europe (same 9 families) | 3,236 | 59.5 / 61.5 / 61.1 | 53.6 / 60.3 / 56.7 | 18.4 / 7.3 / 13.6 |

Open-set detection of the 667 crops from untrained families (AUROC of the maximum softmax probability, FP32 then INT8): training region 0.83 / 0.82 / 0.82 then 0.78 / 0.82 / 0.83; Western Europe 0.53 / 0.50 / 0.49 then 0.50 / 0.50 / 0.49.

## Setup

- **Data:** the notebook fetches only the insect crops (about 200 MB) with one HTTP range request into the 14.4 GB archive, plus the binary and fine-grained label files and the AMI-Traps taxonomy table. Fine-grained labels are mapped to families; crops labelled only "Moth" or "Lepidoptera" are left out of the family task.
- **Tasks:** both train only on North-Eastern America. Moth or not uses all 51,210 crops. The family task uses the 9 families with at least 70 training crops (Tortricidae, Geometridae, Crambidae, Erebidae, Noctuidae, Saturniidae, Pyralidae, Notodontidae, Drepanidae); crops of other families are the unknowns.
- **Model:** MobileNetV2 with ImageNet weights (torchvision's quantizable version), fine-tuned at 128 x 128 for 8 epochs with AdamW and a one-cycle schedule, random crops and flips, three seeds.
- **Quantization:** eager-mode post-training static INT8 (x86 backend, fused conv-batchnorm-ReLU, per-channel weights), calibrated on 1,536 training crops.
- **Metrics:** accuracy and balanced accuracy with paired bootstrap intervals, flip rate, McNemar's exact test, per-class recall change against training frequency (Spearman), open-set AUROC.

**Limitations.** The in-region test set is a random 20% of crops, so crops from the same trap image can sit on both sides of the split: in-region numbers are an upper bound. Three seeds, one architecture and one quantization recipe. The cause of the seed-1 collapse is not yet diagnosed; one candidate is large activation ranges, because the quantizable MobileNetV2 replaces ReLU6 with an unbounded ReLU. Next steps: per-layer activation statistics, quantization-aware training and a TensorFlow Lite comparison.

## Run it

Open the [notebook](notebooks/ami_edge_shift.ipynb) with the Colab badge and run all cells on any GPU runtime (about 15 minutes on an L4). `python scripts/plot_flips.py` redraws the figure from the results file.

## Related studies

- [TinyMWAMNet](https://github.com/Ashhar-Hussain/TinyMWAMNet) and [Evaluation-Code](https://github.com/Ashhar-Hussain/Evaluation-Code): the same question for wildfire detection, where INT8 costs at most 1 point in-domain but up to 5.8 points under shift
- [urdu-quant-fidelity](https://github.com/Ashhar-Hussain/urdu-quant-fidelity): the same question for language models, across English, Urdu script and Roman Urdu
- [intent-routing-llm](https://github.com/Ashhar-Hussain/intent-routing-llm): small models versus LLMs under noisy text

## Data and licence

AMI-Traps: J. Jain et al., "Insect Identification in the Wild: The AMI Dataset", ECCV 2024; data on [Zenodo](https://zenodo.org/records/11358689), MIT licence. Code in this repository: MIT.
