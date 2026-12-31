# Sleep apnea severity under sensor loss

Code, trained networks and result files for "Uncertainty-Aware Sleep Apnea Severity Assessment Under Sensor Loss: Explainable Error Analysis and Adaptive Repeat-Test Decision Support", Anurag Ranjan and Sivakumar Rajagopal, Vellore Institute of Technology.

Research code. It is not a medical device and must not be used for diagnosis.

## Check the results of the paper
```
pip install -r requirements.txt
sh run_analyses.sh python3
```
This starts from the stored network estimates, needs no recordings, and takes about five minutes. The last step, `verify.py`, compares the new results with those used in the paper (`expected/`). `python3 check_models.py` loads the ten networks.

## Contents
| Folder or file | Content |
|---|---|
| `proj/models/` | Ten corrected networks (`cvrFOLD_SEED.pt`), feature scaling of each fold (`normFOLD.npz`), signal quality check with its thresholds (`quality.pkl`) |
| `proj/results/` | Network estimates for all patients and loss patterns, patient split |
| `proj/src/` | All code |
| `frozen_run/` | The original frozen networks and estimates, for the untouched Athens test |
| `expected/` | Result tables used in the paper |
| `ANALYSIS_PLAN.md`, `ATHENS_PROTOCOL.md` | Plans written before the results were seen, and the coding error that was corrected later |

## Main code
- `extract*.py`, `features.py`, `sec.py`: recordings to 30-s features and 1-s inputs; `mimic_loss.py`: dropout patterns; `mnar.py`: loss that depends on the patient
- `net2.py`, `cvr.py FOLD SEED`: network and training. Test fold k, training folds k+2 to k+4, calibration fold k+1, scaling from the training folds only
- `cvpred.py`: estimates; `algos.py`: the other algorithms
- `local.py`, `eval3.py`, `robust.py`: two-part interval and stricter level; `patient_cal.py`: patient-level calibration
- `sir_rules.py`, `sir_cost.py`: decision rules and cost; `sir_shift.py`, `ath_*.py`: Athens; `faults.py`: sensor faults and quality check

## What was and was not tested
All steps in `run_analyses.sh` were run from a fresh copy of this repository and gave the values of the paper. Training from the recordings was done step by step and was not repeated from start to finish as one job. `algos.py`, `cvr.py`, `cvpred.py`, `faults.py` and `mnar.py` need the recordings. `sir_cal.py`, `subgroups2.py` and `review.py` also need age and sex from the Challenge 2018 page or the recordings; their main results are in `expected/`.

## Licence
The code and the trained networks are released under the MIT License (see `LICENSE`). The MIT License does not cover the files in `proj/results/`, `frozen_run/proj/results/` and `expected/`: they are derived from public databases and remain subject to the licences of those databases (see `DATA_SOURCES.md`).

## Use of generative AI
The authors used Claude (Anthropic) for literature search, analysis code, figure and table creation, and drafting and editing of the manuscript. The authors take full responsibility for the final content.
