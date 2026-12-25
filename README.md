# Learning Using Privileged Information

Some information exists while a model is trained and is missing when the model is used. A match can be studied after it has ended, but a prediction is needed while it is being played. Can a model still learn something from that extra information?

This repository contains the experiments of my bachelor's thesis in Data Science and Artificial Intelligence at Maastricht University (2026), _Privileged Information Across Different Domains: Industrial and Gaming_. I rewrote the code from my notebooks as a tested package.

## The two problems

| | Truck failures | Game outcomes |
| --- | --- | --- |
| Data | [Scania APS](https://doi.org/10.24432/C51S51), anonymous sensor values | [League of Legends matches](https://doi.org/10.5281/zenodo.8303397) |
| Question | Is the air pressure system broken? | Which team wins? |
| Available when used | A part of the sensors | The match at 40% of its length |
| Privileged, training only | The remaining sensors | The same match at 80% |
| Score | Area under the precision-recall curve | Area under the ROC curve |

## Two ways to use privileged information

**A support vector machine that learns which examples are hard.** A second set of weights sees the privileged features and lowers the margin for difficult examples. It is trained with small steps, like [Pegasos](https://doi.org/10.1007/s10107-010-0420-4), and is inspired by SVM+ without solving the original SVM+ problem.

**A teacher and a student.** The teacher sees everything. The student sees only what is available in use and learns from the teacher's predictions. In the first variant (KD) it follows a mix of the teacher and the true answer. In the second (TPD) it listens to the teacher only where the teacher is right.

## Results

Privileged information helped with the truck failures and made no real difference for the game outcomes.

| Experiment | Without privileged information | With privileged information |
| --- | --- | --- |
| Truck failures, support vector machine | 0.6074 | **0.6393** |
| Game outcomes, support vector machine | 0.7538 | 0.7534 |
| Game outcomes, teacher and student | 0.7759 | 0.7761 (KD), 0.7763 (TPD) |

For the trucks, the fourth experiment limits how many sensors the student may use, starting with the strongest or with the weakest ones.

![Two line charts. Students with a teacher score slightly higher than the student without one at most sensor budgets.](results/feature-budget.png)

The students with a teacher scored higher than the student without one in 31 of 36 comparisons, on average by 0.008 (KD) and 0.009 (TPD). The differences are small. The number of sensors matters far more than the teacher.

These figures come from the code in this repository. The support vector machines give the same figures as my thesis. The teacher and student experiments differ slightly, because this version uses newer libraries and selected some other settings: the thesis reports 0.7757, 0.7763 (KD) and 0.7760 (TPD) for the game outcomes. In the thesis, both kinds of student beat the one without a teacher at every sensor budget. Here they do not.

## Run it

You need Python 3.11 or newer.

```bash
pip install -e ".[dev]"
pytest
```

The tests use small invented datasets. For the experiments, download the files listed in [data/README.md](data/README.md) and run:

```bash
privileged-information                      # all four experiments
privileged-information svm-trucks --jobs 8  # one experiment on eight cores
```

Results are written to `results/`. They took about a quarter of an hour on a computer with 32 processor threads, running two at a time.

## How the code is organised

| File | Contents |
| --- | --- |
| `data.py` | Loading, splitting and the choice of privileged features |
| `svm.py` | The two support vector machines |
| `distillation.py` | Teacher, student and their targets |
| `experiments.py` | The four experiments |

Details that keep the comparison fair:

- Settings are chosen on training data. The test data is used once, at the end.
- All rows of one match are in the same part of the split.
- The teacher's predictions for a training example come from a teacher that has not seen that example.

## Limits

- Every figure comes from one split and one random seed. Small differences can be chance.
- The truck sensors are anonymous, so the privileged ones are chosen by a statistical rule and not by their meaning.
- In the truck experiments with a teacher, artificial failures were added with SMOTE to balance the classes.
