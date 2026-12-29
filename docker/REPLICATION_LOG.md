---
venue: IROS
year: 2024
repo: kb-pbd__kb-pbd
url: https://github.com/kb-pbd/kb-pbd
commit: 63b7ab5
paper: "Knowledge-based Programming by Demonstration using semantic action models for industrial assembly"
languages: Python, OWL (Turtle)
ros: ROS 1 (only the data recorder; not run)
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/requirements.txt, docker/run_demo.sh, docker/as_released.sh, docker/demo/*.py
base_image: python:3.10-slim-bookworm
gpu_required: "no"
data: "bundled (hand landmarks, 5 recordings, 9662 frames)"
demo: "authors' scripts unchanged, released network on the released data, simple classifiers, ontologies with HermiT and Pellet; CPU, no training"
run_command: "docker build -t osrr/kb-pbd__kb-pbd:demo . && docker run --rm --init --network none osrr/kb-pbd__kb-pbd:demo"
result: partial
result_detail: "Reasoner labels the sample action InsertTerminalBlock and leaves the wrong ones unlabelled (HermiT and Pellet); released network has 4 outputs for 5 classes and puts index finger extension and tripod on the same one: 75.0% on the 4 grasp types (own limit 90%); Tables I and II not reproducible (no videos, robot cell)"
fixes: "missing dc: prefix added in memory; owl:imports left out (404); three classes declared; two type facts added for the sample objects; h5 loaded with compile=False"
image_size: 1.76 GB
build_minutes: "2"
work_minutes: "10"
date: "2026-12-29"
---

## Summary
The paper recognises grasp types from hand landmarks with an LSTM, builds actions from them, and lets an OWL reasoner name the product-specific action. **The reasoning part works** after small repairs. **The released network is not the five-class network of the paper**: it has four outputs. It does fit the released data: idle, small diameter and tip pinch each have their own output, and index finger extension and tripod share one. Tables I and II need videos and a robot cell that are not released. No network was trained.

## Repository
Landmarks (one folder per grasp type), training code, `grasp_recognition_lstm.h5`, two ontologies, a ROS 1 recorder. The README states Apache-2.0, but there is no LICENSE file, `package.xml` says TODO, and both ontologies carry "Copyright (c) 2023 fortiss GmbH. All rights reserved".

## Steps
1. Criterion written before the first run: C1, the network separates the four grasp types in at least 90% of the 50-frame pieces under one naming of its outputs; C2, the reasoner classifies the sample and not the negative cases; C3, both ontologies parse as released. `partial` if C2 passes.
2. As released: `main.py` stops at `No module named 'dataloader'` (the folder is `data_loader`). `data_parser.py` works for three recordings and ends with an IndexError for small_diameter and tip_pinch, which have more data rows (2101, 1949) than labels (1499, 1500). Its files do have 50 rows each; only the printed count is one too low.
3. Run 1 skipped `main.py` because of a wrong check in my script; fixed. The "four of five" lines below were added after seeing run 1.

## Result
**C1 FAIL, C2 PASS, C3 FAIL.** Pieces of 50 frames per network output (in brackets: 30 frames + 20 zero frames, as `config.py` describes):

| recording | output 0 | output 1 | output 2 | output 3 |
|---|---|---|---|---|
| idle | 40 (40) | 0 (0) | 0 (0) | 0 (0) |
| index_finger_extension | 2 (1) | 28 (31) | 1 (1) | 5 (3) |
| tripod | 0 (0) | 36 (34) | 0 (2) | 0 (0) |
| small_diameter | 0 (0) | 1 (2) | 40 (40) | 1 (0) |
| tip_pinch | 1 (0) | 1 (1) | 0 (1) | 36 (36) |

- Four grasp types, best naming: 75.0% (73.0%); with shuffled pieces 31% on average. Post hoc, without index_finger_extension: 152 of 156, 97.4% (96.2%); without tripod: 92.3% (94.2%). The best naming follows the label order. So this looks like a four-class version (idle and three grasps), but the file does not name its outputs. These pieces may be its training data, so the figures are not test accuracies. If each recording simply had one random output, four would be separated in 23% of the cases.
- The file has 12 LSTM units (`config.py`: 8; the paper: "8-layer") and 3000 training steps. `training_result.png` seems to belong to another, five-class network: its first validation loss is about 1.62 (ln 5 = 1.61), and its accuracy levels fit the 43 validation pieces that the released data would give. It ends near 42/43. That network is not released.
- **The data are easy when split at random.** Each type is one short set of takes, and `main.py` mixes pieces of the same take into training and test. Without a neural network, LDA with shrinkage on the mean landmarks gets 97.3% with that split (50 seeds; paper: 96.7%), logistic regression 91.5%, nearest centroid 84.1%, 1-NN 80.5%. Trained on the first 60% of each recording and tested on the last 30%: 81.8%, 80.0%, 67.3%, 67.3%; tip_pinch falls to 9 to 18%. This does not reproduce or refute the 96.7%. No frame is repeated.
- **Ontologies.** `human-action.ttl` does not parse (`Prefix "dc:" not bound`). The three imported ontologies return 404. After the repairs, HermiT and Pellet agree on all 17 cases:
  - `InsertTerminalBlock`: inferred for the authors' `test-pap` without added type facts, and for the sample action (released only as `PickAndPlace`) once its objects are typed as `TerminalBlock` and `TopHatRail`; without these two facts it is not. Not inferred with a wrong or missing pick or place object.
  - `ScrewTightening`: inferred for `object:ScrewDriver`, not for another tool (only `UseTool`), nor for `core:ScrewDriver`, a second class of that name.
  - The four actions of Table III, written by me in the same style, are recognised, and two mixed-up ones are not.
  - "Not inferred" is not "refused": no classes are disjoint, so a wrong `InsertTerminalBlock` label is accepted as consistent.
- Example process: Grasp, Hold, Release in order, with increasing time stamps (5.70 s of holding). The robot target x (0.03998 m) equals the release pose minus the stored offset of 0.14 m.
- Paper arithmetic: 2130 / (3029 - 121) = 73.246% (table 73.24, text 73.23); 70.3% of all frames. Table I averages 89.95%, as "around 90%". The data set of 8000 frames would be four recordings of 2000; five are released, with 1806 to 2101 frames each.

## How to reproduce
```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/kb-pbd__kb-pbd.git && cd kb-pbd__kb-pbd
docker build -t osrr/kb-pbd__kb-pbd:demo .
mkdir -p out && chmod 777 out && docker run --rm --init --network none -v "$PWD/out:/out" -e OUT_DIR=/out osrr/kb-pbd__kb-pbd:demo
```
About 20 s on 2 CPUs. The last line is `[demo] RESULT: FAIL (C1 FAIL, C2 PASS, C3 FAIL)`: that is the expected outcome. `out` gets the network outputs, the predictions, the reasoner classes and a figure.

## Limitations / notes
- Not run: video to landmarks, action segmentation, robot tasks, the ROS recorder, any training. The video baseline and Tables I and II cannot be checked.
- The result file writes `http://www.w3.org/2006/timeInstance` (prefix without `#`), so its time stamps do not use the classes of `human-action.ttl`. Types pointing to undefined blank nodes were left out of the reasoner input.
- Review (main session): the network was rewritten in plain NumPy from the weights in the h5 file: same outputs (largest difference 1.5e-6), same table, 75.0 / 97.4 / 92.3%. Plain LDA (no shrinkage) gives 97.8% with the random split and 72.7% (55 pieces) with the split in time, so the size of the drop depends on the classifier. Class definitions, sample action and the 404 of the three imports checked by hand; the reasoners were not run again.
