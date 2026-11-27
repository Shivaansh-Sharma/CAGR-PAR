# CAGR-PAR
### Counterfactual Attribute-Graph Repair for Annotation-Efficient Cross-Domain Pedestrian Attribute Recognition

This repository contains the implementation and experimental code for **CAGR-PAR**, a framework for annotation-efficient cross-domain pedestrian attribute recognition (PAR).

The project investigates whether **attribute-graph structure** can be used to diagnose cross-domain shift, guide target-domain annotation acquisition, and improve adaptation when only a limited number of target labels are available.

---

## 📌 Overview

Pedestrian Attribute Recognition (PAR) aims to predict multiple semantic attributes of a pedestrian from an image, such as clothing and appearance attributes.

A major challenge in practical PAR systems is **cross-domain distribution shift**. A model trained on one pedestrian dataset may perform poorly on another because the visual distribution and, importantly, the relationships between attributes can change across domains.

CAGR-PAR addresses this problem using an **attribute co-occurrence graph** and investigates two major components:

1. **GraphShift** — a graph-aware target sample acquisition strategy.
2. **Graph-aware adaptation with counterfactual/edge-specific graph repair** — a graph consistency mechanism for adapting the model using a small number of target labels.

The experimental framework evaluates these components against conventional active-learning, domain-adaptation, and acquisition strategies.

---

## 🔬 Research Questions

The experiments are designed around five main questions:

### Q1 — Does the attribute graph shift between domains?

We compare attribute co-occurrence graphs between the source and target domains and distinguish actual cross-domain graph shift from finite-sample graph noise.

### Q2 — Does GraphShift select better target samples?

GraphShift is evaluated against Random and several established acquisition strategies under different target-label budgets.

### Q3 — Why can graph-guided acquisition underperform?

The experiments analyze the types of samples selected by each policy and investigate whether GraphShift introduces undesirable changes in the target-label distribution.

### Q4 — Does graph consistency improve adaptation?

We compare ordinary adaptation with graph-aware adaptation and investigate whether **edge-specific graph repair** provides additional benefits when target-label budgets are small.

### Q5 — How do limited target labels compare with zero-label adaptation?

The experiments compare annotation-based approaches with zero-label domain-adaptation methods and their corresponding controls.

---

## 🧠 CAGR-PAR Framework

The overall framework consists of two connected stages.

### 1. Attribute Graph Construction

The method represents relationships between the 11 shared pedestrian attributes using an attribute co-occurrence graph.

The graph is constructed using **Normalized Pointwise Mutual Information (NPMI)**.

For attributes \(i\) and \(j\):

\[
G_{ij}
=
\frac{
\ln\left(\frac{p_{ij}}{p_i p_j}\right)
}{
-\ln(p_{ij})
}
\]

The resulting graph represents positive and negative associations between attribute pairs.

For 11 attributes, there are:

\[
\frac{11(11-1)}{2}=55
\]

unique attribute relationships.

---

### 2. GraphShift

GraphShift uses the discrepancy between source-domain attribute structure and the model's predicted target-domain structure to identify potentially informative target samples.

The acquisition mechanism combines:

- graph-shift information,
- model uncertainty,
- feature coverage/diversity.

The objective is to identify target samples that can provide useful information for adapting to the shifted domain.

---

### 3. Target Annotation

Selected target images are assigned labels through the simulated annotation/label-oracle mechanism.

Experiments are performed under multiple target-label budgets.

The target test set remains inaccessible until final evaluation.

---

### 4. Graph-Aware Adaptation

After acquiring target labels, a target attribute graph is estimated.

Because small annotation budgets can produce unreliable estimates for individual attribute relationships, CAGR-PAR uses **edge-specific repair**.

For well-supported relationships, the observed target-label graph receives greater influence.

For poorly supported relationships, the model's predicted graph provides additional support.

The repaired graph is then used as a regularization signal during adaptation.

---

## 📊 Datasets

The experiments use two pedestrian attribute recognition datasets:

### PA-100K

- 100,000 pedestrian images
- Outdoor surveillance imagery
- Official train/validation/test split
- Used as one of the source/target domains

### PETA

- Approximately 19,000 pedestrian images
- Constructed from multiple pedestrian datasets
- Contains identity-related grouping information
- Identity-safe splitting is used to avoid leakage

The experiments use **11 attributes shared between PA-100K and PETA**.

The framework evaluates both transfer directions:

```text
PA-100K → PETA
PETA → PA-100K
```

---

## 🧪 Experimental Setup

The final notebook uses a locked experimental configuration.

### Profiles

The notebook contains three execution profiles:

| Profile | Purpose |
|---|---|
| `smoke` | Small run for checking that the pipeline executes |
| `dev` | Development/debugging experiments |
| `full` | Final experimental protocol |

The final run uses:

- 5 random seeds
- Full source data
- 6 source-training epochs
- 224 × 224 image resolution
- Frozen experimental settings
- Both transfer directions

The final seeds are:

```text
42
123
2026
3407
7777
```

---

## ⚙️ Main Configuration

Important frozen settings include:

```text
Graph repair:
    Union support
    τ = 100

Graph consistency loss:
    λ = 5

GraphShift:
    Max-normalised scoring
    w = 0.7

UDA:
    Learning-rate scale = 0.03
    Adversarial weight = 0.1
    300 steps

AADA:
    80 steps per budget
```

The notebook uses fixed model selection rather than selecting checkpoints using the target test set.

---

## 🧩 Baselines

The acquisition experiments compare CAGR-PAR/GraphShift against multiple baseline policies, including:

- Random
- BADGE
- CLUE
- Uncertainty
- Diversity
- CoreSet
- CRAB
- Additional acquisition baselines implemented in the notebook

Domain-adaptation experiments additionally evaluate methods including:

- DANN
- CDAN
- DALN
- AADA
- Corresponding control configurations

---

## 📈 Evaluation

The primary evaluation metric is **balanced mean Accuracy (mA)**.

The experiments additionally analyze:

- Attribute-level performance
- Graph discrepancy
- Graph recovery error
- Target-domain label distribution
- Paired statistical comparisons
- Annotation efficiency
- Area Under the Learning Curve (AULC)
- Robustness across random seeds
- Computational cost

The experimental analysis is designed to separate the effect of:

1. sample acquisition,
2. graph consistency,
3. graph repair,
4. domain adaptation,
5. annotation budget.

---

## 📁 Repository Structure

A recommended repository structure is:

```text
CAGR-PAR/
│
├── CAGR_PAR_V4D_final_v3.ipynb
│
├── README.md
│
├── data/
│   └── README.md
│
├── results/
│   └── README.md
│
├── figures/
│   └── README.md
│
└── LICENSE
```

### Main notebook

```text
CAGR_PAR_V4D_final_v3.ipynb
```

This notebook contains the complete experimental pipeline, including:

- environment setup
- configuration
- dataset loading
- preprocessing
- identity-safe splitting
- attribute mapping
- attribute graph construction
- graph-shift analysis
- GraphShift acquisition
- baseline acquisition policies
- domain adaptation
- graph-aware adaptation
- graph repair
- statistical analysis
- AULC analysis
- robustness analysis
- computational-cost analysis
- reproducibility information
- final audit

---

## 💻 Requirements

The final experimental environment used:

```text
Python 3.12.10
PyTorch 2.11.0+cu128
torchvision 0.26.0+cu128
NumPy 2.5.2
pandas 3.0.5
scikit-learn 1.9.0
SciPy 1.18.1
CUDA 12.8
```

GPU acceleration is recommended.

The final run was executed using an:

```text
NVIDIA GeForce RTX 3050 Laptop GPU
4 GB VRAM
```

The notebook automatically uses mixed-precision execution when a CUDA-capable GPU is available.

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd CAGR-PAR
```

### 2. Create a Python environment

Using Conda:

```bash
conda create -n cagr-par python=3.12
conda activate cagr-par
```

Or using `venv`:

```bash
python -m venv cagr-par-env
```

Activate the environment:

**Windows**

```bash
cagr-par-env\Scripts\activate
```

**Linux/macOS**

```bash
source cagr-par-env/bin/activate
```

### 3. Install dependencies

Install the required packages:

```bash
pip install torch torchvision numpy pandas scipy scikit-learn matplotlib tqdm
```

For CUDA-enabled PyTorch, install the appropriate PyTorch build for your CUDA environment.

### 4. Prepare the datasets

Download and prepare:

- PA-100K
- PETA

The dataset files are **not included in this repository**.

Place the datasets in the locations expected by the configuration/data-loading section of the notebook.

### 5. Open the notebook

```bash
jupyter notebook CAGR_PAR_V4D_final_v3.ipynb
```

or:

```bash
jupyter lab CAGR_PAR_V4D_final_v3.ipynb
```

### 6. Select the execution profile

The notebook provides:

```text
smoke
dev
full
```

For reproducing the final experimental protocol, use:

```text
full
```

The final configuration uses five random seeds and both transfer directions.

---

## 🔐 Data Leakage and Evaluation Protocol

A major design consideration in this implementation is preventing target-label leakage.

The experimental protocol uses:

- an unlabeled target acquisition pool,
- a separate target validation set,
- a separate target test set.

The target test labels are reserved for final evaluation.

For PETA, identity-aware splitting is used because multiple images can belong to the same pedestrian.

The implementation also uses a label-oracle mechanism so that target labels are only exposed through the intended annotation process.

---

## ♻️ Reproducibility

The notebook fixes random seeds and records:

- Python version
- PyTorch version
- torchvision version
- NumPy version
- pandas version
- SciPy version
- scikit-learn version
- CUDA version
- GPU information
- experimental seeds
- learning rates
- training schedules
- acquisition settings
- graph-repair configuration
- adaptation settings

The final notebook also performs an audit of the working directory to verify whether the run produced unexpected files.

---

## 📌 Important Note About the Final Notebook

`CAGR_PAR_V4D_final_v3.ipynb` represents the **locked final experimental run**.

The final protocol should not be modified when attempting to reproduce the reported results.

In particular, avoid changing:

- random seeds
- label budgets
- acquisition settings
- graph-repair parameters
- training schedules
- model-selection rules
- adaptation hyperparameters

unless you are intentionally conducting a new experiment.

---

## 📚 Research Paper

This repository accompanies the research manuscript:

> **CAGR-PAR: Counterfactual Attribute-Graph Repair for Annotation-Efficient Cross-Domain Pedestrian Attribute Recognition**

The method investigates attribute-graph shift, graph-guided annotation acquisition, and graph-aware cross-domain adaptation for pedestrian attribute recognition.

---

## 👥 Authors

**Feroz Ahmad**  
Department of Computer Science and Engineering  
Punjab Engineering College (Deemed to be University), Chandigarh, India

**Dipayan Chowdhury**  
Department of Computer Science and Engineering  
Punjab Engineering College (Deemed to be University), Chandigarh, India

**Shivaansh Sharma**  
Department of Computer Science and Engineering  
Punjab Engineering College (Deemed to be University), Chandigarh, India

**Harman Singh**  
Department of Computer Science and Engineering  
Punjab Engineering College (Deemed to be University), Chandigarh, India

**Mentor:** Dr. Shilpa

---

## 📜 Citation

If you use this code or methodology in your research, please cite the corresponding paper.

```bibtex
@article{cagrpar2026,
  title   = {CAGR-PAR: Counterfactual Attribute-Graph Repair for Annotation-Efficient Cross-Domain Pedestrian Attribute Recognition},
  author  = {Ahmad, Feroz and Chowdhury, Dipayan and Sharma, Shivaansh and Singh, Harman},
  year    = {2026}
}
```

> Update the BibTeX entry with the final journal/conference venue, DOI, volume, pages, and publication year once the paper is formally published.

---

## 📄 License

This repository is intended for **academic and research use**.

Please check the licenses and terms of use of the PA-100K and PETA datasets before downloading, redistributing, or using them.

---

## ⭐ Acknowledgements

We acknowledge **Punjab Engineering College (Deemed to be University), Chandigarh**, Department of Computer Science and Engineering, and our mentor **Dr. Shilpa** for guidance and support throughout the project.

---

## 🔎 Keywords

```text
Pedestrian Attribute Recognition
Cross-Domain Learning
Domain Adaptation
Active Learning
Annotation-Efficient Learning
Computer Vision
Attribute Graph
NPMI
GraphShift
Graph Repair
Graph Neural Networks
Machine Learning
Deep Learning
PA-100K
PETA
PyTorch
```
