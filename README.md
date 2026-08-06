# Reliability-Calibrated Propagation

RCP constructs a downstream representation for graphs with missing node attributes. The workflow calibrates structural messages from pseudo-missing nodes, aggregates protected recovery trajectories, builds corroborating evidence views, and deploys the retained representation.

![RCP framework](docs/Framework.svg)

## Setup

Create an environment with PyTorch and PyTorch Geometric, then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

The PyG and OGB loaders place datasets under the directory passed with `--data-root`.

## Reproduce RCP

Run one dataset and one missingness environment:

```bash
python run_rcp.py \
  --data-root /path/to/data \
  --datasets cora \
  --environments 40_10_50_random \
  --gpu 0
```

Run the complete benchmark workflow (11 datasets × 8 missingness environments):

```bash
python run_rcp.py \
  --data-root /path/to/data \
  --gpu 0
```

The eight environment names are:

```text
40_10_50_random          40_10_50_degree
40_10_50_feature_norm   40_10_50_class
10_10_80_random          10_10_80_degree
10_10_80_feature_norm   10_10_80_class
```

Outputs are written to `outputs/<dataset>_<environment>_seed<seed>/` with the recovered state, deployment representation metrics, protocol metadata, and a summary CSV.

## Datasets

The workflow covers Cora, CiteSeer, PubMed, WikiCS, Amazon-Computers, Amazon-Photo, Amazon-ratings, Chameleon, Squirrel, Flickr, and OGBN-Arxiv. Dataset-specific dimensions and propagation settings are recorded in `configs/datasets.json`.

## Citation

If you use RCP, please cite the accompanying paper.
