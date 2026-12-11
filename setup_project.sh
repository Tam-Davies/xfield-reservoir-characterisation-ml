
#!/bin/bash

# X-Field Reservoir ML Project Structure
# Run from the project root directory.

set -e

echo "Creating X-Field project structure..."

# Directories
directories=(
    "notebooks"
    "data/raw/las"
    "data/interim"
    "data/processed"
    "data/external"
    "references/published_reports"
    "references/reference_tables"
    "outputs/figures"
    "outputs/tables"
    "outputs/models"
    "src/xfield"
    "scripts"
    "docs"
)

for directory in "${directories[@]}"; do
    mkdir -p "$directory"
done

# Essential project files
files=(
    "README.md"
    "requirements.txt"
    ".gitignore"
    "src/xfield/__init__.py"
    "docs/RESEARCH_LOG.md"
)

for file in "${files[@]}"; do
    if [ ! -f "$file" ]; then
        touch "$file"
    fi
done

# Requirements
cat > requirements.txt << 'EOF'
lasio
numpy
pandas
matplotlib
seaborn
scipy
scikit-learn
jupyter
ipykernel
openpyxl
EOF

# Git ignore rules
cat > .gitignore << 'EOF'
# Python
__pycache__/
*.py[cod]
.venv/
venv/

# Jupyter
.ipynb_checkpoints/

# Data
data/raw/
data/interim/
data/processed/

# Generated outputs
outputs/figures/
outputs/tables/
outputs/models/

# Research documents
references/published_reports/*.pdf

# Environment variables
.env
EOF

# README
cat > README.md << 'EOF'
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
EOF

# Research log
cat > docs/RESEARCH_LOG.md << 'EOF'
# X-Field Research Log

## Research Objective
Predict reservoir porosity and permeability using machine learning
applied to well-log data from six X-Field wells.

## Dataset
- Well X-1
- Well X-2
- Well X-3
- Well X-4
- Well X-5
- Well X-6

## Notebook Progress

- [ ] Notebook 01: Data Ingestion and Quality Control
- [ ] Notebook 02: Exploratory Data Analysis
- [ ] Notebook 03: Petrophysical Data Preparation
- [ ] Notebook 04: Feature Engineering
- [ ] Notebook 05: Model Development
- [ ] Notebook 06: Blind-Well Validation
- [ ] Notebook 07: Model Evaluation and Interpretation

## Methodological Notes

Published core measurements will be used as reference evidence
where available. Aggregate core statistics must not be treated
as depth-matched sample-level ground truth.
EOF

echo ""
echo "Project structure created successfully!"
echo ""
echo "Next: place your six LAS files in data/raw/las/"
echo "Open the project with: code ."
