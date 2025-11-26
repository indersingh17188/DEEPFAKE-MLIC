# 🧠 Multi-Label Deepfake Classification (ML-DF)  

[![Python 3.8](https://img.shields.io/badge/python-3.8-blue.svg)](#environment)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3+-ee4c2c.svg)](https://pytorch.org/)

> Official PyTorch implementation of our paper:  
> **[Multi-label Deepfake Classification](https://orbilu.uni.lu/bitstream/10993/55909/1/DeepFake_MLIC_InderPalSINGH_MMSP2023_camera_ready%20.pdf)**  
> Inder Pal Singh, Nesryne Mejri, Van Dat Nguyen, Enjie Ghorbel, Djamila Aouada  
> *IEEE MMSP 2023*  


---

## ✨ Overview
Traditional deepfake detection methods treat the task as **binary classification** (real vs. fake), which limits interpretability.  
In reality, a forged image can result from **multi-step manipulations** (e.g., swapping eyes + modifying hair).  

👉 In this work, we **reformulate deepfake detection as a multi-label classification problem**, where each label corresponds to a manipulation type.  

We benchmark:  
- **Direct methods (CNN-only):** ResNet-50, ResNet-101, TResNet-M  
- **Indirect methods (CNN + GCN):** ML-GCN, IML-GCN, ML-AGCN  

Our experiments highlight that more realistic datasets are crucial for robust deepfake detection.


<p align="center">
  <img src="docs/motivation.png" width="600"><br>  
  <em>Fig. 1 (a) Examples of multi-step manipulations, (b) Existing methods formulating deepfake detection as a binary classification task, and (c) we propose to reformulate it as multi-label classification.</em>  
</p>

---

## 📚 Dataset
We build on the **Deep-Seq dataset** ([ECCV 2022](https://www.ecva.net/papers/eccv_2022/papers_ECCV/papers/136730710.pdf)), originally proposed for image-to-sequence tasks.  
We adapt it for **multi-label classification**:

- **Seq-Com-Deepfake:** manipulations of facial attributes (e.g., bangs, beard, eyeglasses).  
- **Seq-Att-Deepfake:** manipulations of facial components (e.g., eyes, mouth, nose).  

Each image may undergo **1–5 manipulations**, yielding a label vector of size 5.  

Example label sets:  
- `facial_attributes = ['Bangs', 'Eyeglasses', 'Beard', 'Smiling', 'Young']`  
- `facial_components = ['Nose', 'Eye', 'Eyebrow', 'Lip', 'Hair']`  

👉 Download the dataset: [SeqDeepFake GitHub](https://github.com/rshaojimmy/SeqDeepFake)

---

## 📊 Graph Data (for Indirect Methods)
Graph-based approaches require **node embeddings** + **adjacency matrices**. We provide them under `data/`:  

```
data/facial_attr/
 ├── attr_adj_5.pkl
 ├── attr_features_PCA_5.pkl
 └── facial_attr_5_glove_word2vec.pkl

data/facial_comp/
 ├── comp_adj_5.pkl
 ├── comp_features_PCA_5.pkl
 └── facial_comp_5_glove_word2vec.pkl
```

---

## ⚙️ Installation
Use a lightweight Python venv:

```bash
python3 -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip setuptools wheel
```

Install PyTorch that matches your CUDA (pick one):

```bash
# CUDA 12.1
pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.3.1 torchvision==0.18.1
# CUDA 11.8
# pip install --index-url https://download.pytorch.org/whl/cu118 torch==2.3.1 torchvision==0.18.1
# CPU only
# pip install --index-url https://download.pytorch.org/whl/cpu torch==2.3.1 torchvision==0.18.1
```

Then the rest (Python 3.8-friendly pins):

```bash
pip install numpy==1.24.4 pandas==2.0.3 scikit-learn==1.3.2 \
            pillow==10.4.0 matplotlib==3.7.5 tqdm==4.66.4 \
            opencv-python==4.10.0.84 cython>=0.29.36 \
            "pycocotools>=2.0.7; sys_platform != 'win32'" \
            "pycocotools-windows>=2.0.0.2; sys_platform == 'win32'"
```

> **InPlaceABN** (optional, for TResNet variants using it) compiles a CUDA extension and needs a CUDA toolkit (`nvcc`):
>
> ```bash
> export TORCH_CUDA_ARCH_LIST="8.6"   # e.g., 7.5=T4/2080Ti, 8.0=A100, 8.6=RTX30xx, 8.9=RTX40xx
> pip install -vvv git+https://github.com/mapillary/inplace_abn.git
> ```

---

## 🚀 Training
All training/validation runs are unified under `main.py`.  
By default, the loss is **ASL** (Asymmetric Loss). Use `--loss softmargin` for `MultiLabelSoftMarginLoss`.

### 🔹 Direct Methods (CNN-only)
Example: training **TResNet-M** on facial attributes
```bash
python main.py /path/to/dataset --dataset facial_attributes --model-name tresnet_m
```

Other available CNNs:
```bash
--model-name resnet50
--model-name resnet101
```

### 🔹 Indirect Methods (CNN + GCN)
Requires graph + node embeddings:  
Example: training **ML-AGCN** on facial attributes
```bash
python main.py /path/to/dataset --dataset facial_attributes   --graph-path data/facial_attr/attr_adj_5.pkl   --feature-path data/facial_attr/attr_features_PCA_5.pkl   --model-name tresnet_m_2agcn
```

To use **word embeddings** instead of PCA features:
```bash
--feature-path data/facial_attr/facial_attr_5_glove_word2vec.pkl
```

---

## ⚡ Quick Start (Train & Evaluate in 5 Minutes)

### ▶ Seq-Attr-Deepfake (facial attributes)
Train a ResNet-50 baseline:
```bash
python main.py /path/to/seq_attr --dataset facial_attributes --model-name resnet50 --epochs 40 --batch-size 128
```

Evaluate best checkpoint:
```bash
python main.py /path/to/seq_attr --dataset facial_attributes --model-name resnet50 --phase test --model-path runs/facial_attributes/checkpoint_bestresnet50.pth
```

### ▶ Seq-Com-Deepfake (facial components)
Train ML-AGCN with word embeddings:
```bash
python main.py /path/to/seq_comp --dataset facial_components   --graph-path data/facial_comp/comp_adj_5.pkl   --feature-path data/facial_comp/facial_comp_5_glove_word2vec.pkl   --model-name tresnet_m_2agcn --epochs 40 --batch-size 128
```

Evaluate best checkpoint:
```bash
python main.py /path/to/seq_comp --dataset facial_components --model-name tresnet_m_2agcn --phase test --model-path runs/facial_components/checkpoint_besttresnet_m_2agcn.pth
```

---

## 📈 Results (MMSP 2023)
- **Direct methods (ResNet, TResNet)** achieve strong baseline performance.  
- **Indirect methods (GCN-based)** leverage label dependencies but show dataset-sensitivity.  
- **ASL loss** improves recall and F1 scores, especially in challenging multi-manipulation cases.  

📖 See full results and analysis in the [paper PDF](./DeepFake_MLIC_InderPalSINGH_MMSP2023_camera_ready.pdf).

---

## 📄 Citation
If you use this repository, please cite:
```bibtex
@inproceedings{singh2023multi,
  title={Multi-label Deepfake Classification},
  author={Singh, Inder Pal and Mejri, Nesryne and Nguyen, Van Dat and Ghorbel, Enjie and Aouada, Djamila},
  booktitle={IEEE International Workshop on Multimedia Signal Processing (MMSP)},
  year={2023},
  organization={IEEE}
}
```

Also see:  
- 📘 **[ML-AGCN (ICIP 2022)](https://gitlab.com/uniluxembourg/snt/cvi2/phd/inder/ml-agcn)** 
- 📘 **[IML-GCN (AAAI-W 2022)](https://gitlab.com/uniluxembourg/snt/cvi2/phd/inder/iml-gcn)** 

---

## 🙌 Acknowledgements and Resources
>This work is supported by the **Luxembourg National Research Fund (FNR)** under **BRIDGES2021/IS/16353350/FaKeDeTeR** and **UNFAKE ref.16763798**, and by **Post Luxembourg**.

We thank the authors of the following works that inspired and supported our research:  

- **ASL (ICCV 2021, Ridnik et al.):** 📄 [Paper](https://openaccess.thecvf.com/content/ICCV2021/html/Ridnik_Asymmetric_Loss_for_Multi-Label_Classification_ICCV_2021_paper.html) · 💻 [Code](https://github.com/Alibaba-MIIL/ASL)  
- **ML-GCN (CVPR 2019, Chen et al.):** 📄 [Paper](https://openaccess.thecvf.com/content_CVPR_2019/papers/Chen_Multi-Label_Image_Recognition_With_Graph_Convolutional_Networks_CVPR_2019_paper.pdf) · 💻 [Code](https://github.com/chenzhao-zju/ML-GCN)  
- **TResNet (WACV 2021, Ridnik et al.):** 📄 [Paper](https://openaccess.thecvf.com/content/WACV2021/html/Ridnik_TResNet_High_Performance_GPU-Dedicated_Architecture_WACV_2021_paper.html) 

### 📝 Our Related Work
We also build upon our previous contributions in multi-label image classification: 

- **IML-GCN (AAAI 2022, Singh et al.):** 📄 [Paper](https://orbilu.uni.lu/bitstream/10993/49421/1/AAAI_IML_GCN__Camera_ready_.pdf) · 💻 [Code](https://gitlab.com/uniluxembourg/snt/cvi2/phd/inder/iml-gcn)  

- **ML-AGCN (ICIP 2022, Singh et al.):** 📄 [Paper](https://orbilu.uni.lu/bitstream/10993/49421/1/AAAI_IML_GCN__Camera_ready_.pdf) · 💻 [Code](https://gitlab.com/uniluxembourg/snt/cvi2/phd/inder/iml-gcn)  

## License
This software is ©University of Luxembourg and is licensed under the Apache 2.0 license. See LICENSE.txt

---