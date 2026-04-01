<div align="center">
<h1 align="center">Segment Any Target Change (SATC)</h1>

<h3>Seeing Beyond Labels: Open-Vocabulary Change Detection for Remote Sensing</h3>
</div>

## Overview

* **SATC** is a framework built upon SAM3 for open-vocabulary change detection. Given bi-temporal images and user-provided textual prompts, it identifies changes corresponding to the target categories specified by the user. The framework consists of a **Spatial-Semantic Fusion (SIF)** module and two complementary change decision strategies: a **spatial-based comparator (Spatial Comparator)** and a **semantic-based comparator (Semantic Comparator)**.

<p align="center">
  <img src="figures/Overview.png" alt="ModelOverview" width="90%">
</p>

## Get Started
### Prerequisites:
Since this project relies on SAM3.0 for inference, please follow the [official GitHub repository](https://github.com/facebookresearch/sam3) to set up the environment. You also need to download the corresponding pretrained weights from [Hugging Face](https://huggingface.co/facebook/sam3) or [ModelScope](https://modelscope.cn/models/facebook/sam3).

You also need to install additional dependencies by running:
```
pip install -r requirements.txt
```

### Data preparation
To evaluate the model on the test set, please organize the dataset in the following structure:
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

### Inference
We provide scripts for both demo testing and dataset evaluation. Please modify the image or dataset paths in `test.sh`, and set the model checkpoint path in `SATC.py`.

If you need to customize hyperparameters, please refer to `configs/building_dataset_config.py` and `configs/second_config.py`.
