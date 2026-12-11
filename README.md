# X-Field Reservoir Characterisation Using Machine Learning

## Research Objective

Develop machine learning models to predict reservoir porosity
and permeability from well-log measurements across six X-Field wells.

## Project Structure

- notebooks/: Sequential research notebooks
- data/raw/las/: Original LAS well-log files
- data/interim/: Intermediate datasets
- data/processed/: Prepared modelling datasets
- data/external/: External datasets
- references/: Published research and reference datasets
- outputs/figures/: Generated plots
- outputs/tables/: Generated tables
- outputs/models/: Trained models
- src/xfield/: Reusable Python modules
- scripts/: Utility scripts
- docs/: Research documentation

## Environment Setup

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Register the Jupyter kernel:

```bash
python -m ipykernel install --user \
    --name xfield-ml \
    --display-name "Python (XField ML)"
```
