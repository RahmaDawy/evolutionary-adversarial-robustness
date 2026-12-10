# Adversarial Attacks and Ensemble Robustness on Fashion-MNIST

Can evolutionary algorithms fool an image classifier using only its output probabilities, and does an ensemble stop them?

This project attacks a CNN with a **Genetic Algorithm (GA)** and **Genetic Programming (GP)**, then tests a **5-model voting ensemble** as a defence.

## Key results (ε = 0.10, L∞; 200 images; mean of 3 attack seeds)

Attack success rate (lower means a more robust model):

| Scenario | GA | GP | Random search |
|---|---|---|---|
| Attack on baseline CNN | **62.2 %** | 17.8 % | 38.5 % |
| Baseline adversarials moved to ensemble (soft) | 10.1 % | 8.7 % | 9.2 % |
| Baseline adversarials moved to ensemble (hard) | 11.2 % | 9.0 % | 12.7 % |
| Attack run directly on ensemble (soft) | **61.8 %** | 10.4 % | 23.8 % |

**Takeaway:** the ensemble blocks most adversarial images crafted for the baseline, but a GA that queries the ensemble itself succeeds about as often as against the single CNN.

![Attack success rate](results/asr_comparison.png)

## Methods

| Part | Approach |
|---|---|
| Baseline | Small 2-layer CNN (92.17 % clean test accuracy) |
| GA attack | Per-image perturbation evolved inside the ε ball; tournament selection, uniform crossover, decaying Gaussian mutation |
| GP attack | One reusable program built from 19 functions, evolved on 200 images and tested on 200 unseen ones |
| Ensemble | `small_cnn`, `bn_cnn`, `mlp`, `aug_cnn`, `adv_cnn` (PGD-trained); soft and hard voting |
| Attack baseline | Random ±ε sign noise with the same maximum query budget as the GA |

## Examples

![Original, adversarial and difference images](results/examples.png)

## Run it

A GPU is recommended (Google Colab or Kaggle).

```bash
git clone  https://github.com/RahmaDawy/evolutionary-adversarial-robustness.git
cd evolutionary-adversarial-robustness
pip install torch torchvision deap numpy pandas matplotlib jupyter
jupyter notebook notebook.ipynb
```

Run all cells. Fashion-MNIST downloads automatically. Set `QUICK_TEST = True` in the config cell for a short check run. Tables and figures are saved to `results/`.

## Repository layout

```
├── notebook.ipynb    # full pipeline
├── DOCUMENTATION.md    # design, experiments, analysis, limitations
├── README.md
└── results/            # figures and CSV tables
```

## Documentation

See [DOCUMENTATION.md](DOCUMENTATION.md).

## Author

Rahma, AI and Data Science, Egypt-Japan University of Science and Technology (E-JUST). Individual project for the Machine Learning course.
