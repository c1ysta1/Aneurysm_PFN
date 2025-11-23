# (Medical Research) Aneurysm-PFN Hybrid Prediction Model

Novel Hybrid Architecture for Aneurysm Prediction!

- Aneurysm-PFN, the first hybrid prediction model combining TabPFN and MLP (validated for medical data analysis).
- Innovative dynamic weight fusion mechanism that automatically adjusts weight distribution based on model confidence and calibration quality.

<p align="center"><img src="figs/Algorithm-flow-chart.png" width="900"/></p>

> [**Aneurysm-PFN: A Hybrid Prediction Model Combining TabPFN and MLP**](https://example.com/paper)
>
> Research Team
>
> *[Paper Link](https://example.com/paper)*

## Abstract

  Rupture of intracranial aneurysms is associated with high mortality; however, current risk assessment relies mainly on imaging findings and physician experience and is insufficiently sensitive for small aneurysms. To address small-sample, multicenter tabular data, we developed and validated a dynamically weighted model (Aneurysm-PFN) that integrates a multilayer perceptron (MLP) and a tabular prior-data fitted network (TabPFN) for prediction of intracranial aneurysm rupture risk and comparison with conventional models  We retrospectively included data from 2036 patients with unruptured intracranial aneurysms from three hospitals, encompassing 105 demographic, CT angiography (CTA) and MR angiography (MRA) imaging, and computational fluid dynamics features, from which 21 key features were selected for model construction. Aneurysm-PFN uses a dynamic gating mechanism to balance the contributions of the MLP and TabPFN and was evaluated with an 80:20 training-to-test split. In the test set, the model achieved an accuracy of 92.3% (95% CI: 89.7%–94.9%), sensitivity of 92.8% (95% CI: 90.3%–95.3%), F1 score of 0.923 (95% CI: 0.901–0.946), and area under the receiver operating characteristic curve (AUC) of 0.94 (95% CI: 0.90–0.98), all of which outperformed traditional machine learning and single deep learning models. Even in the presence of class imbalance, the model demonstrated good stability and interpretability, providing an effective tool for noninvasive aneurysm risk assessment using small-sample, multicenter data and showing promise for clinical translation.

## 0 Prediction Performance

- Calibration curve comparison

<p align="center"><img src="figs/calibration_comparison.png" width="700"/></p>

- Decision curve analysis

<p align="center"><img src="figs/decision_curve_analysis.png" width="700"/></p>

- Three-center forest plot

<p align="center"><img src="figs/three_center_forest_plot.png" width="800"/></p>

## File Structure

```
Aneurysm-PFN/
├── LICENSE
├── README.md                 # Project documentation
├── main.py                   # Main script for training and prediction
├── exp/                      # Experimental configurations and results
│   ├── configs/
│   └── results/
├── figs/                     # Visualization figures
│   ├── Algorithm-flow-chart.png
│   ├── calibration_comparison.png
│   ├── cluster_correlation_heatmap.png
│   ├── decision_curve_analysis.png
│   ├── feature_target_correlation.png
│   └── three_center_forest_plot.png
└── src/                      # Source code directory
    ├── __init__.py
    ├── analysis/             # Analysis modules
    │   ├── correlation_analysis.py
    │   └── hybrid_shap_analysis.py
    ├── models/               # Model implementations
    │   ├── __init__.py
    │   ├── hybrid_model.py   # Aneurysm-PFN model
    │   ├── mlp_model.py      # MLP model
    │   ├── probability_calibration.py
    │   └── weight_fusion.py  # Dynamic weight fusion mechanisms
    ├── utils/                # Utility functions
    │   └── convert_to_npy.py
    └── visualization/        # Visualization tools
        ├── __init__.py
        └── visualization.py
```

## 1 Installation

- Clone the code repository

```
git clone https://github.com/example/Aneurysm-PFN.git
cd Aneurysm-PFN
```

- Install Python dependencies (recommended: Python 3.11+ and PyTorch 1.12.0+)

```shell
conda create -n aneurysm python=3.11
conda activate aneurysm
pip install torch==1.12.0+cu116 torchvision==0.13.0+cu116
```

- Other dependencies
  - CUDA 11.6+ (for GPU acceleration)
  - scikit-learn 1.0+
  - numpy 1.22+
  - pandas 1.4+

## 2 Data Preparation

Prepare your medical dataset with the following recommended format:

 Data file: Support Excel (.xlsx) or CSV format

## 3 Usage

### 3.1 Basic Usage

Run the main program for model training and prediction:

```shell
python main.py
```

### 3.2 Custom Parameters

You can modify the following parameters in `main.py`:

- `file_path`: Data file path
- `feature_file`: Feature file path
- Aneurysm-PFN parameters:
  - `tabpfn_weight_base`: TabPFN base weight
  - `mlp_weight_base`: MLP base weight
  - `n_features`: Number of features to select

## 4 Core Components

### 4.1 AneurysmPFNModel

The Aneurysm-PFN is the core of the entire framework, integrating feature selection, model training, weight fusion, and probability calibration:

```python
from src.models.hybrid_model import AneurysmPFNModel

# Create Aneurysm-PFN instance
hybrid_model = AneurysmPFNModel()

# Train the model
training_results = hybrid_model.train(X_train, y_train)

# Predict
predictions = hybrid_model.predict(X_test)
```

### 4.2 Weight Fusion Mechanism (WeightFusion)

The weight fusion module implements three fusion strategies:

1. `optimize_fusion_weights`: Optimize weights based on AUC and Brier score
2. `dynamic_weight_fusion`: Dynamically adjust weights based on model confidence
3. `adaptive_calibration_weight_fusion`: Adaptively adjust weights based on calibration quality

### 4.3 Probability Calibration (ProbabilityCalibration)

Ensures the reliability of predicted probabilities, improving the clinical utility of the model through advanced calibration techniques.

## 5 Visualization Features

The project provides rich visualization features, including:

- Calibration curve plotting
- Multi-model calibration curve comparison
- Decision curve analysis
- Comprehensive report generation



## 6 Contribution Guidelines

Contributions to the project are welcome through:

1. Submitting bug reports and feature suggestions
2. Improving code and documentation
3. Applying and extending this model in your research

## 7 License

This project is licensed under the MIT License. See the LICENSE file for details.

