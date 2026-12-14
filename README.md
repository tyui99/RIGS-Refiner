# RIGS-Refiner

**Where does a segmentation mask need a second look?** A model might get the center of a polyp right but miss part of its edge. RIGS-Refiner estimates which regions are most likely to need correction and focuses its updates there.

The original segmentation model stays frozen. A 519-parameter module works on its predictions, so researchers can study the effect of refinement without retraining the backbone.

[Paper](https://arxiv.org/abs/2607.03058) · APSIPA ASC 2026 · Oral · [Refiner implementation](model/post_rigs_refiner.py)

Install:

```bash
pip install -r requirements.txt
```

Data:
- `docs/datasets.md`

Training:

```bash
python main.py --preset paper_main --data-root ./data/light/kvasirseg --host-checkpoint ./runs/checkpoints/host_a.pth
python main.py --preset ablation_t1 --data-root ./data/light/kvasirseg --host-checkpoint ./runs/checkpoints/host_a.pth
python main.py --preset ablation_t2 --data-root ./data/light/kvasirseg --host-checkpoint ./runs/checkpoints/host_a.pth
python main.py --preset ablation_no_risk_update --data-root ./data/light/kvasirseg --host-checkpoint ./runs/checkpoints/host_a.pth
python main.py --preset paper_alt_protocol --data-root ./data/light/kvasirseg --host-checkpoint ./runs/checkpoints/host_b.pth
```

Validation:

```bash
python scripts/eval.py --preset paper_main --checkpoint ./runs/checkpoints/paper_main.pth --data-root ./data/light/kvasirseg
```

Mask Refinement:

```bash
python scripts/postprocess.py --input-dir predictions/raw --output-dir predictions/refined
```
