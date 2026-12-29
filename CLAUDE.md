# CLAUDE.md

Dataset, LSTM grasp recognition and OWL ontologies of "Knowledge-based Programming by Demonstration using semantic action
models for industrial assembly" (IROS 2024).

## Layout
- `dataset/<type>/{data,label,timestamp}.txt`: hand landmarks, one frame per row, 21 points x (x, y, z), wrist at the origin.
- `grasp_recognition_lstm/`: training code (`main.py`), loader, parser, and a trained network with 4 outputs.
- `ontologies/human-action.ttl` (classes) and `programming-by-demonstration-result.ttl` (one recorded action).
- `msg/`, `srv/`, `scripts/data_recorder.py`: ROS 1 recorder; needs a hand-landmark publisher that is not included.

## Docker (replication files, CPU, no training)
```
docker build -t osrr/kb-pbd__kb-pbd:demo .
docker run --rm --init --network none osrr/kb-pbd__kb-pbd:demo
```
`docker/run_demo.sh` runs `as_released.sh` (authors' scripts unchanged), then `docker/demo/`: `network.py` (released network on
the released data), `baselines.py`, `ontology.py` (rdflib, HermiT, Pellet), `summary.py`. Set `OUT_DIR` to keep the output.

## Known problems of the release
- `main.py` imports `dataloader.lstm_loader`; the file is `data_loader/data_loader.py`. `model_path` is empty (`os.chdir('')`).
- `grasp_recognition_lstm.h5` has 4 outputs and 12 LSTM units; `config.py` says 5 classes and 8. Load it with `compile=False`.
- `human-action.ttl` uses `dc:` without declaring it; its three `owl:imports` return 404.
- `small_diameter` and `tip_pinch` have more data rows than labels and time stamps.
