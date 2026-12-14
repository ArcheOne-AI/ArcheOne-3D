<p align="center">
  <!-- Asset: repository logo (light and dark SVG), height 56px -->
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/archeone-logo/archeone-logo-dark.svg">
    <img src="assets/archeone-logo/archeone-logo.svg" alt="ArcheOne-3D" height="56">
  </picture>
</p>

<h1 align="center">ArcheOne-3D: Grounding Any 3D Object in the Wild</h1>

<p align="center">
  <a href="https://dk-liang.github.io/">Dingkang Liang</a><sup>1,2</sup>, Sifan Tu<sup>1</sup>, Yilin Zhao<sup>1</sup>, Luofei Tan<sup>1</sup>,
  Xin Zhou<sup>1</sup>, Xianjin Wu<sup>1</sup>, Yiran Guan<sup>1</sup>,
  <a href="https://scholar.google.com/citations?user=UeltiQ4AAAAJ">Xiang Bai</a><sup>1&dagger;</sup>
  <br>
  <sup>1</sup>Huazhong University of Science and Technology &nbsp;&nbsp; <sup>2</sup>ArcheOne AI
  <br>
  <sup>&dagger;</sup>Corresponding author
</p>

<p align="center">
  <a href="https://archeone-ai.github.io/ArcheOne-3D"><img alt="Project page" src="https://img.shields.io/badge/Project-Page-14917F?style=for-the-badge"></a>
  <a href="https://arxiv.org/abs/2612.19038v1"><img alt="Paper: arXiv" src="https://img.shields.io/badge/Paper-arXiv-B31B1B?style=for-the-badge"></a>
  <a href="https://huggingface.co/ArcheOne-AI/ArcheOne-3D"><img alt="Model: Hugging Face" src="https://img.shields.io/badge/Model-Hugging%20Face-FFD21E?style=for-the-badge"></a>
  <a href="https://huggingface.co/datasets/ArcheOne-AI/ArcheOne-3D-Data"><img alt="Dataset: Hugging Face" src="https://img.shields.io/badge/Dataset-Coming%20soon-FFD21E?style=for-the-badge"></a>
  <a href="https://huggingface.co/datasets/ArcheOne-AI/ArcheOne-3D-Bench"><img alt="Dataset: Hugging Face" src="https://img.shields.io/badge/Benchmark-HUGGINGFACE-FFD21E?style=for-the-badge"></a>
  <a href="https://github.com/ArcheOne-AI/ArcheOne-3D"><img alt="Code" src="https://img.shields.io/badge/Code-GitHub-181717?style=for-the-badge"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache%202.0-6B7280?style=for-the-badge"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-1F3D75?style=for-the-badge">
</p>

<p align="center">
  <b>Any scene, any object, metric 3D boxes from any instruction.</b>
</p>

<p align="center">
  <img src="assets/readme/intro.png" alt="ArcheOne-3D grounds objects from instructions, labels and 2D prompts into metric 3D boxes" width="760">
</p>

ArcheOne-3D is an MLLM capable of grounding any 3D objects in the wild. Trained on a large-scale instruction-guided grounding dataset, it acquires native 3D grounding capabilities to **directly** predict the **metric 3D bounding box** of referred instances from monocular observations and natural language instructions. Furthermore, it can incorporate depth inputs to further enhance detection accuracy.


## 📣 News

- **[2026/12/14]** We release the [paper](https://arxiv.org/search/?query=ArcheOne-3D&searchtype=all) and the [code](https://github.com/ArcheOne-AI/ArcheOne-3D).
- **[2026/12/14]** We release the [ArcheOne-3D model](https://huggingface.co/ArcheOne-AI/ArcheOne-3D) and [evaluation data](https://huggingface.co/datasets/ArcheOne-AI/ArcheOne-3D-Bench).

## 🧠 Overview

<p align="center">
  <img src="assets/readme/framework.png" alt="ArcheOne-3D architecture: vision, spatial, language and 2D prompt inputs in one multimodal sequence, structured 3D boxes out" width="840">
</p>

All the model needs to do is integrate multimodal inputs into a unified token sequence and generate 3D bounding box responses via autoregressive decoding.
The response forms a JSON array with one entry per referred object,
`[x, y, z, w, h, l, roll, pitch, yaw]` plus a category label. Centers and sizes are in meters in
camera coordinates, while Euler angles are normalized by π.


## 📚 Dataset

<p align="center">
  <img src="assets/readme/table_dataset_comparison.png" alt="Comparison with representative 3D detection and grounding datasets, listing scene type, images, 3D boxes, categories, language and primary task" width="820">
</p>

ArcheOne-3D-Data provides large-scale, high-quality 3D bounding boxes across in-the-wild scenes, paired with diverse natural language instructions, serving as the foundation for ArcheOne-3D to acquire native 3D grounding capabilities.


<p align="center">
  <img src="assets/readme/dataset_pipeline.png" alt="ArcheOne-3D-Data construction: data collection, instruction annotation, and quality control" width="840">
</p>

We develop a reliable annotation pipeline to obtain and filter high-quality instruction-3D instance pairs from raw images and 3D box assets.
## 📈 Results

ArcheOne-3D demonstrates superior performance in both in-domain and out-of-domain evaluations, and further serves as an effective foundation to enhance robotic manipulation.


### In-domain results
Across all instruction types, ArcheOne-3D significantly outperforms competing methods, including the larger RynnBrain1.1-9B and the specialist 3D detector WildDet3D. Moreover, incorporating depth information further doubles our performance.

<p align="center">
  <img src="assets/readme/table_main_results.png" alt="Main results on the in-domain benchmark. Each cell reports AP_I and AP_D for 2D box, 2D point and label prompts, category-aware and category-free description, knowledge and spatial reasoning, and overall" width="1000">
</p>


<p align="center">
  <img src="assets/readme/grounding_combined.jpg" alt="Out-of-domain qualitative results on ScanNet, Stereo4D and SUNRefer, with bird's-eye-view ground-truth and prediction comparisons" width="1000">
</p>



### Out-of-domain Results

ScanNet presents unseen scenes, Stereo4D introduces depth data from different sources, and SUNRefer provides out-of-domain natural language descriptions. Across all three out-of-domain benchmarks, ArcheOne-3D achieves leading performance.
<p align="center">
  <img src="assets/readme/table_ood_results.png" alt="Out-of-domain results on ScanNet, Stereo4D and SUNRefer, reporting AP_D, ODS, Acc@0.5 and Acc@0.25" width="760">
</p>




<p align="center">
  <img src="assets/readme/ood_visualization.jpg" alt="Out-of-domain qualitative results on ScanNet, Stereo4D and SUNRefer, with bird's-eye-view ground-truth and prediction comparisons" width="1000">
</p>


### Transfer to embodied manipulation

ArcheOne-3D learns native 3D grounding capability from general-scene data and effectively transfers this capability to embodied tasks, yielding clear improvements.

<p align="center">
  <img src="assets/readme/table_manipulation.png" alt="Embodied manipulation performance of VLA policies initialised from Qwen3.5-4B and ArcheOne-3D on LIBERO and RoboTwin2.0 C2C" width="440">
</p>


## 🚀 Installation
Clone the repository and build the environment:
```bash
git clone https://github.com/ArcheOne-AI/ArcheOne-3D.git
cd ArcheOne-3D

mkdir -p thirdparty
git clone https://github.com/facebookresearch/sam2.git \
  thirdparty/sam2  # 2D prompt encoder
git clone https://github.com/Robbyant/lingbot-depth.git \
  thirdparty/lingbot-depth  # RGBD encoder

conda create -y -n archeone-3d python=3.12
conda activate archeone-3d
bash setup_env.sh

source model_setting.sh
```

## 📦 Model and Data Preparation

### Getting Checkpoints
```bash
mkdir models
```
For training from scratch:
```bash
hf download Qwen/Qwen3.5-4B \
  --local-dir models/qwen3.5-4b

hf download facebook/sam2.1-hiera-large sam2.1_hiera_large.pt \
  --local-dir models/sam2

hf download robbyant/lingbot-depth model.pt \
  --local-dir models/lingbot-depth
```

Our trained ArcheOne-3D checkpoint:
```bash
hf download ArcheOne-AI/ArcheOne-3D \
  --local-dir models/ArcheOne-3D
```
To provide missing camera intrinsics during inference:
```bash
git clone https://github.com/ShngJZ/WildCamera.git \
  thirdparty/WildCamera  
wget -O models/wild_camera_all.pth \
  'https://huggingface.co/datasets/Shengjie/WildCamera/resolve/main/checkpoint/wild_camera_all.pth?download=true'
```

### Training Data

```
Coming Soon
```

### Evaluation Data
```bash
mkdir data
hf download ArcheOne-AI/ArcheOne-3D-Bench --repo-type dataset --local-dir data/archives
for archive in data/archives/*.tar.gz; do tar -xzf "$archive" -C data; done
```
## 🧪 Training and Evaluation
Build the cache before training:
```bash
bash scripts/export.sh
bash scripts/train.sh
```
Evaluation across all seven instruction types:
```bash
bash scripts/eval_with_depth.sh
bash scripts/eval_wo_depth.sh
```

### 🔍 Inference
Use one of the examples:

```bash
python scripts/inference.py --example microphone-point
```

List all examples:

```bash
python scripts/inference.py --list-examples
```

Run RGB-only inference with a custom natural-language instruction:

```bash
python scripts/inference.py \
  --type 3 \
  --prompt "the red mug on the table" \
  --image path/to/scene.jpg
```

Run depth-assisted inference. Depth values should be in millimeters:

```bash
python scripts/inference.py \
  --type 2 \
  --prompt "chair" \
  --image path/to/scene.jpg \
  --depth path/to/depth_mm.npz
```

| `type` | Prompt format | Description |
|---:|---|---|
| `0` | `[x1, y1, x2, y2]` | 2D bounding-box prompt. Coordinates are pixel coordinates from top-left. |
| `1` | `[x, y]` | 2D point prompt. Coordinates are pixel coordinates from top-left. |
| `2` | `"chair"` | Category prompt, such as `chair`, `bottle`, or `person`. |
| `3` | Natural-language text | Just tell ArcheOne-3D what you want, such as `"the red mug on the table"`. |

## 📋 TODO

- [ ] Release ArcheOne-3D-Data

## 📝 Citation

```bibtex
@article{liang2026archeone3d,
  title   = {ArcheOne-3D: Grounding Any 3D Object in the Wild},
  author  = {Liang, Dingkang and Tu, Sifan and Zhao, Yilin and Tan, Luofei and
             Zhou, Xin and Wu, Xianjin and Guan, Yiran and Bai, Xiang},
  journal = {arXiv preprint arXiv:2612.19038},
  year    = {2026}
}
```

## 📜 License

The code is released under the [Apache License 2.0](LICENSE).

## 🙏 Acknowledgements

We thank the authors of [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-4B), [LingBot-Depth](https://github.com/Robbyant/lingbot-depth), [SAM 2.1](https://github.com/facebookresearch/sam2), [ms-swift](https://github.com/modelscope/ms-swift), and [WildDet3D](https://arxiv.org/abs/2604.08626) for their open-source releases.
