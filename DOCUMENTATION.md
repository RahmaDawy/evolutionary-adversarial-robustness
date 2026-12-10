# Project Documentation
**Adversarial Attacks and Robustness Evaluation of Machine Learning Models (Project A)**
Rahma, E-JUST, Machine Learning course

## 1. Objective
Study how small input changes mislead an image classifier, generate such changes with GA and GP, and measure whether an ensemble improves robustness. All attacks are black-box and score-based: they see output probabilities, never gradients.

## 2. Dataset
Fashion-MNIST: 10 clothing classes, 28×28 grayscale. It is small, so the thousands of queries evolutionary search needs stay cheap, and it is harder than MNIST.

| Split | Size | Use |
|---|---|---|
| Train | 55,000 | model training |
| Validation | 5,000 | GA tuning (50 images), GP evolution (200 images) |
| Test | 10,000 | clean accuracy and the 200 attack images |

The attack set is class-balanced and contains only images the baseline classifies correctly. Tuning, GP evolution and attack sets do not overlap.

## 3. Models
All use Adam with a one-cycle schedule (max lr 2e-3), batch size 256. Weights are frozen during attacks.

| Model | Description | Epochs | Clean test accuracy |
|---|---|---|---|
| `small_cnn` (baseline) | 2 conv layers (32, 64) + dense 128 | 10 | 92.17 % |
| `bn_cnn` | 4 conv layers with batch norm, dropout | 10 | 93.31 % |
| `mlp` | dense 512, 256, dropout | 15 | 89.73 % |
| `aug_cnn` | wider CNN, random-shift augmentation | 15 | 92.34 % |
| `adv_cnn` | CNN (64, 128), half of each batch PGD-5 at ε = 0.10 | 15 | 89.27 % |
| Ensemble, soft voting | mean probability | | 92.85 % |
| Ensemble, hard voting | majority, probabilities break ties | | 92.88 % |

## 4. Genetic Algorithm attack
| Component | Design |
|---|---|
| Chromosome | 28×28 array g in [-1, 1]; adversarial image = clip(x + ε·g, 0, 1) |
| Fitness (minimised) | ReLU(margin + 0.02) + λ·‖δ‖₂/(28ε), where margin = p(true) − max p(other) |
| Initialisation | 25 % random signs, 50 % block sign patterns, 25 % small noise |
| Selection | tournament (k = 3), 2 elites |
| Crossover | uniform, probability 0.9 |
| Mutation | Gaussian per gene (rate 0.15, σ 0.5, both decaying); optional patch mutation |
| Stopping | 10 generations after first success, or 120 generations |
| Population | 50 |

The L∞ limit holds by construction. The first fitness term drives misclassification; once it is zero, the second shrinks the perturbation.

**Tuning** (50 validation images): resolution {14, 28}, λ {0.05, 0.1}, patch probability {0, 0.3}. Chosen: 28, 0.05, 0. Patch mutation tied at the top success rate (58 %) with slightly higher L2, so it is switched off in the final runs. Resolution 14 gave lower L2 (about 1.5 against 2.0) with slightly lower success (56 %).

## 5. Genetic Programming attack
| Component | Design |
|---|---|
| Terminals | input image `X`, `NOISE`, `CHECK`, `STRIPES`, `VSTRIPES`, `BLOCKS`, random constants |
| Functions (19) | `add`, `sub`, `mul`, `scale`, `blur`, `sharpen`, `edge`, `lap`, `dilate`, `erode`, `inv`, `neg`, `thresh`, `absv`, four one-pixel shifts, `fadd` |
| Fitness (minimised) | (1 − ASR) + 0.5·mean positive margin + 0.1·normalised L2 + 0.001·tree size |
| Operators | tournament (5), one-point crossover (0.7), subtree mutation (0.25) |
| Limits | strongly typed, maximum height 7 |
| Population / generations | 300 / 50 |

Program output P is projected as δ = ε·tanh(2·standardise(P)), so every program respects the budget.

**Best program (seed 0, evolved against the baseline):**

```
mul(shift_u(BLOCKS), shift_l(VSTRIPES))
```

`BLOCKS` is a 4×4 checkerboard and `VSTRIPES` is a pattern of 2-pixel column stripes. Each is shifted by one pixel (up and left), then they are multiplied, which flips the stripe signs from block to block. The program does not use `X`: it is a **universal perturbation**, the same texture added to every image. This is consistent with its equal success on evolution and unseen images (17.8 % each, averaged over seeds).

## 6. Evaluation protocol
- **Direct:** crafted on the baseline, tested on the baseline.
- **Transfer:** the same images tested on both ensembles, `bn_cnn`, `mlp` and `aug_cnn`.
- **Adaptive:** attack run against the soft-voting ensemble itself.

Attacks are repeated with seeds 0, 1, 2. Models are trained once, so the spread reflects attack randomness only. ASR is the share of correctly classified images that become wrong.

## 7. Results

### Direct and adaptive
| Target | Attack | Adversarial accuracy | ASR | L∞ | L2 | Queries per image |
|---|---|---|---|---|---|---|
| Baseline | GA | 37.8 % | 62.2 % | 0.098 | 1.98 | 2,807 |
| Baseline | GP | 82.2 % | 17.8 % | 0.098 | 2.24 | 1* |
| Baseline | Random | 61.5 % | 38.5 % | 0.100 | 2.38 | 3,838 |
| Ensemble (soft) | GA | 38.0 % | 61.8 % | 0.099 | 1.88 | 3,231 |
| Ensemble (soft) | GP | 89.7 % | 10.4 % | 0.099 | 2.18 | 1* |
| Ensemble (soft) | Random | 75.8 % | 23.8 % | 0.100 | 2.38 | 4,687 |

\* GP first spends about 2.38 million queries evolving the program. Each ensemble query runs 5 models.

Clean accuracy on the attack set is 100 % for the baseline and 99.5 % for the soft ensemble.

### Transfer (ASR)
| Evaluated on | GA | GP | Random |
|---|---|---|---|
| Ensemble (soft) | 10.1 % | 8.7 % | 9.2 % |
| Ensemble (hard) | 11.2 % | 9.0 % | 12.7 % |
| `bn_cnn` | 25.3 % | 27.8 % | 29.6 % |
| `aug_cnn` | 10.2 % | 12.9 % | 13.9 % |
| `mlp` | 4.3 % | 0.5 % | 3.0 % |

### Effect of ε
Run on 60 attack images with seed 0. All three attacks get stronger as ε grows; GA is strongest against the baseline at every ε tested, reaching about 90 % at ε = 0.20.

![ε ablation](results/eps_ablation.png)

### Convergence
![Convergence](results/convergence.png)

## 8. Discussion
- **GA against GP.** GA tailors a perturbation to each image and is far stronger, at about 2,800 queries per image. GP pays once and then applies instantly, but one program is much weaker. It also scored below random search, although random search spends thousands of queries on each image.
- **Does the ensemble help?** Against transferred attacks, yes: GA success falls from 62.2 % to about 10 %. Against an adaptive GA, no: 61.8 %.
- **Transfer is weak in general.** Random noise transfers about as well as GA or GP images, so the transfer results show that adversarials found on the baseline are specific to it more than they show a strong defence.
- **Voting type.** Soft and hard voting are close on clean data and on transferred attacks. Adaptive attacks were run on soft voting only.
- **Cost of diversity.** The ensemble is slightly below `bn_cnn` on clean accuracy and costs 5 model evaluations per query.

## 9. Limitations
One dataset; 200 attack images; L∞ only; one training seed; adversarial training at a single ε; no adaptive attack on hard voting; `adv_cnn` was not evaluated on its own under attack.

## 10. Reproducibility
Seeds are fixed, parameters are in one config cell, and the notebook writes CSV tables (including run times in `all_runs.csv`) to `results/`. GPU results may differ slightly between hardware.

## 11. References
1. H. Xiao, K. Rasul, R. Vollgraf. Fashion-MNIST. arXiv:1708.07747, 2017.
2. F.-A. Fortin et al. DEAP: Evolutionary Algorithms Made Easy. JMLR 13, 2012.
3. A. Paszke et al. PyTorch. NeurIPS, 2019.
4. A. Madry et al. Towards Deep Learning Models Resistant to Adversarial Attacks. ICLR, 2018.
5. J. Koza. Genetic Programming. MIT Press, 1992.
6. M. Alzantot et al. GenAttack (related work on GA black-box attacks). GECCO, 2019.
