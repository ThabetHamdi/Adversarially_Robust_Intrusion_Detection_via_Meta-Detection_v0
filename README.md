# Adversarially Robust Intrusion Detection via Meta-Detection

A defense-in-depth approach to detecting adversarial attacks against ML-based Network Intrusion Detection Systems (NIDS). This project demonstrates that while adversarial examples can fool primary IDS classifiers, a meta-detection layer using behavioral signals can identify adversarial traffic with high accuracy.

## Overview

Modern ML-based IDS are vulnerable to adversarial perturbations. This project implements:
- **Baseline IDS**: PyTorch MLP classifier trained on CIC-IDS2017 dataset
- **Adversarial Attacks**: FGSM implementation for network traffic
- **Meta-Detector**: Secondary classifier using entropy, gradient norms, and latent space analysis to detect adversarial samples

## Key Results

| Attack Strength (ε) | IDS Accuracy | Meta-Detector Accuracy |
|---------------------|--------------|------------------------|
| 0.01                | 99.89%       | 99.81%                |
| 0.10                | 71.30%       | 99.81%                |
| 0.20                | 29.05%       | 99.81%                |
| 0.30                | 15.61%       | 99.81%                |

**Insight**: Even when adversarial attacks reduce IDS accuracy to near-random guessing, the meta-detector maintains 99.8% detection rate.

## Project Structure

```
adversarial-ids/
├── data/
│   ├── raw/              # CIC-IDS2017 CSV files (not included)
│   └── processed/        # Preprocessed data
├── models/
│   └── mlp_torch.py      # PyTorch MLP architecture
├── src/
│   ├── preprocessing.py       # Data loading and preprocessing
│   ├── train_baseline.py      # Train baseline IDS
│   ├── train_torch.py         # PyTorch training script
│   ├── fgsm_attack.py         # FGSM attack implementation
│   ├── test_fgsm.py           # Test FGSM effectiveness
│   ├── entropy_analysis.py    # Entropy distribution analysis
│   ├── gradient_analysis.py   # Gradient norm analysis
│   ├── meta_detector.py       # Meta-detection training
│   └── full_comparison.py     # Complete evaluation pipeline
│   ├── prepare_friday_ddos.py             # Create Friday DDoS binary CSV (processed)
│   ├── prepare_thursday_webattacks.py     # Create Thursday WebAttacks binary CSV (processed)
│   ├── merge_datasets.py                  # Merge Friday + Thursday datasets
│   ├── train_ids_merged.py                # Train IDS on merged dataset
│   ├── layer_entropy_gradient_analysis.py # Layer entropy/gradient analysis (Friday)
│   ├── layer_entropy_gradient_analysis_merged.py # Layer entropy/gradient analysis (Fri+Thu)
│   ├── plot_layer_behavior.py             # Plot layer entropy/gradient comparisons
│   └── plot_comparison_fri_vs_fri_thu.py  # Plot cross-dataset robustness comparisons
└── requirements.txt
```

## Installation

```bash
# Clone the repository
git clone https://github.com/ThabetHamdi/Adversarially_Robust_Intrusion_Detection_via_Meta-Detection_v0.git
cd Adversarially_Robust_Intrusion_Detection_via_Meta-Detection_v0

# Create virtual environment
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # Linux/Mac

# Install dependencies
pip install torch torchvision torchaudio
pip install scikit-learn pandas numpy matplotlib
```

## Dataset Setup

Download the CIC-IDS2017 dataset from the [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html).

Place the CSV files in `data/raw/`:
- `Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv`
- `Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv`
- `Monday-WorkingHours.pcap_ISCX.csv`
- (Additional days as needed)

## Usage

### 1. Test Data Loading
```bash
python src/test_load.py
python src/test_preprocessing.py
```

### 2. Train Baseline IDS
```bash
python src/train_baseline.py    # Scikit-learn version
python src/train_torch.py        # PyTorch version
```

### 3. Test Adversarial Attacks
```bash
python src/test_fgsm.py
```

### 4. Run Analysis Scripts
```bash
python src/entropy_analysis.py      # Visualize entropy distributions
python src/gradient_analysis.py     # Visualize gradient norms
python src/meta_detector.py         # Train and evaluate meta-detector
python src/layer_entropy_gradient_analysis.py          # Save layer entropy/gradient (Friday)
python src/layer_entropy_gradient_analysis_merged.py   # Save layer entropy/gradient (Fri+Thu)
```

### 5. Full Evaluation
```bash
python src/full_comparison.py
```

### 6. Cross-Dataset (Fri + Thu) Pipeline

This pipeline prepares two binary datasets (Friday DDoS and Thursday Web Attacks), merges them, and trains a PyTorch IDS on the merged data.

```bash
python src/prepare_friday_ddos.py
python src/prepare_thursday_webattacks.py
python src/merge_datasets.py
python src/train_ids_merged.py
```

Optional: plot cross-dataset comparisons (entropy robustness figure):

```bash
python src/plot_comparison_fri_vs_fri_thu.py
```

## Methodology

### 1. Baseline IDS Training
- Feature extraction from network flows (78 features)
- Standard scaling and label encoding
- Multi-layer perceptron (128 → 64 → 2)
- Binary classification: BENIGN vs DDoS

### 2. FGSM Attack
Fast Gradient Sign Method to generate adversarial examples:
```
x_adv = x + ε × sign(∇_x L(θ, x, y))
```

### 3. Meta-Detection Features
- **Prediction Entropy**: Measure of model uncertainty
- **Gradient L2 Norm**: Sensitivity of loss to input perturbations  
- **Latent Distance**: Deviation from expected latent representations

### 4. Meta-Classifier
Logistic regression trained on behavioral features to distinguish clean vs adversarial samples.

## Limitations & Future Work

**Current Limitations:**
- Single attack type (FGSM) - need PGD, C&W, adaptive attacks
- Trained/tested on same data distribution
- Simple MLP baseline - not state-of-the-art IDS
- No evaluation against adaptive attackers aware of meta-detector
- Single dataset (CIC-IDS2017)

**Planned Improvements:**
- Adversarial training for robust baseline
- Cross-dataset evaluation (UNSW-NB15, KDD Cup)
- Stronger attack methods
- Real-time detection performance analysis
- Network packet validity constraints
- Ablation studies on detection features

## References

- CIC-IDS2017 Dataset: [UNB Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html)
- FGSM Attack: Goodfellow et al., "Explaining and Harnessing Adversarial Examples" (2015)
- Adversarial Detection: Various meta-detection and statistical testing approaches

## License

MIT License - see LICENSE file for details

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{adversarial-ids-meta-detection,
  author = {Thabet Hamdi},
  title = {Adversarially Robust Intrusion Detection via Meta-Detection},
  year = {2026},
  publisher = {GitHub},
  url = {https://github.com/ThabetHamdi/Adversarially_Robust_Intrusion_Detection_via_Meta-Detection_v0}
}
```

## Contributing

Contributions welcome! Areas for improvement:
- Additional attack methods
- More sophisticated meta-detection features
- Cross-dataset validation
- Real-world deployment considerations

## Contact

For questions or collaboration: [Your Contact Info]
