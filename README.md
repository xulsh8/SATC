<div align="center">
<h1 align="center">Segment Any Target Change (SATC)</h1>

<h3>Open-Vocabulary Change Detection via Spatially Gated Instance Verification and Selective Semantic Supplementation</h3>
</div>

## Overview

**SATC** detects changes in user-specified categories across two remote sensing images using frozen SAM3 weights. The **Spatial-Semantic Change (SSC)** score uses spatial overlap to decide when to check semantic differences. **Semantic-Instance Fusion (SIF)** preserves verified instance masks and selectively adds semantic regions to recover missed changes.

<p align="center">
  <img src="figures/Overview.png" alt="ModelOverview" width="90%">
</p>

## Get Started
### Prerequisites
Set up the CUDA environment following the [SAM3 instructions](https://github.com/facebookresearch/sam3). Download the pretrained weights from [Hugging Face](https://huggingface.co/facebook/sam3) or [ModelScope](https://modelscope.cn/models/facebook/sam3) and place them at `sam3/checkpoint/sam3.pt`. Run the commands below from the repository root so that Python uses the bundled SAM3 implementation.

You also need to install additional dependencies by running:
```
pip install -r requirements.txt
```

### Data preparation
For building change detection, use matching filenames in all three directories. List one filename per line in `test.txt`, including the extension. Encode unchanged pixels as 0 and changed pixels as 255 in the binary masks.
```
├── /dataset_path
  ├── test
  │   ├── T1
  │   │   ├──00001.png
  │   │   ├──00002.png
  │   │   ...
  │   │
  │   ├── T2
  │   │   ... 
  │   │
  │   └── GT
  └── test.txt   # Data name list  
```

For SECOND, use `T1`, `T2`, `GT1`, and `GT2` for the two images and the two color-coded change annotations. A pixel is positive if the target class occurs in either annotation. Keep the original label colors.

### Inference

Replace the example paths with your own. The demo writes `demo_result.png`. Dataset evaluation saves masks and metrics under `Visual_res/<dataset>/`, with a separate subdirectory for each SECOND category.

```bash
python SATC_demo.py --data_name LEVIR-CD_256 --img1_path ./sample/T1/1.png --img2_path ./sample/T2/1.png
python eval_SATC.py --data_name LEVIR-CD_256 --data_path ./LEVIR-CD/test --list_path ./LEVIR-CD/test.txt
python eval_SATC.py --data_name SECOND --type_name low_vegetation --data_path ./SECOND/test --list_path ./SECOND/test.txt
```

### Evaluation settings

All configurations use an instance confidence threshold of 0.30 and an SSC spatial threshold of 0.50. The tables give the change threshold and area divisor used for each evaluation. An area divisor of 1 disables semantic supplementation. The scripts process images at their supplied resolution. Prepare the tiles before running evaluation.

| Dataset argument | Input size | Change threshold | Area divisor |
|---|---|---:|---:|
| `LEVIR-CD_256` | 256 × 256 | 0.60 | 200 |
| `LEVIR-CD_1024` | 1024 × 1024 | 0.60 | 200 |
| `WHU-CD` | 256 × 256 | 0.40 | 50 |
| `S2Looking` | 1024 × 1024 | 0.40 | 1 |
| `BANDON` | 1024 × 1024 | 0.40 | 20 |

For the main LEVIR-CD comparison, split each full image into 16 non-overlapping tiles. The alias `LEVIR-CD` selects `LEVIR-CD_256`. Use `LEVIR-CD_1024` for the full-resolution prompt configuration. Split each 2048 × 2048 BANDON pair and its mask into four non-overlapping tiles.

Run SECOND once per category on the same 512 × 512 image pairs. Compute F1 and IoU from pooled pixel counts for each category, then average each metric over the six categories with equal weights.

| SECOND category argument | Change threshold | Area divisor |
|---|---:|---:|
| `building` | 0.30 | 20 |
| `tree` | 0.10 | 100 |
| `water` | 0.10 | 1 |
| `low_vegetation` | 0.40 | 1 |
| `surface` | 0.25 | 1 |
| `playground` | 0.60 | 1 |

See [building configurations](configs/building_dataset_config.py) and [SECOND configurations](configs/second_config.py) for the exact prompts. Each list entry is a single query, including entries that contain commas.
