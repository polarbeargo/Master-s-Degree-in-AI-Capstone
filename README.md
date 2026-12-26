# Master's Degree in AI Capstone Projects

This repository contains seven AI projects completed for a master's degree program. They progress from Python and data-workflow foundations through exploratory statistics and supervised machine learning to deep learning, agentic workflows, generative modeling, and an industry-integrated synthesis project.

## Projects

| Project | Focus | Main deliverable | Data or model |
|---|---|---|---|
| [AI Programming Foundations](#1-ai-programming-foundations) | Python data cleaning and exploratory analysis | `data_workflow.ipynb` | UCI Iris |
| [Conduct a Statistical Analysis Using Python](#2-conduct-a-statistical-analysis-using-python) | Exploratory analysis and hypothesis testing | `analysis.ipynb` | UCI Bank Marketing |
| [Applied Machine Learning](#3-applied-machine-learning) | Multiclass wine-quality classification | `modeling.ipynb` | UCI Wine Quality |
| [Deep Learning Systems](#4-deep-learning-systems) | Satellite land-cover image classification | `deep_learning.ipynb` | EuroSAT RGB |
| [Agentic Workflows](#5-agentic-workflows) | Semi-autonomous scholarly paper discovery | `agentic_system.ipynb` | Crossref API |
| [Generative AI Applications](#6-generative-ai-applications) | Unsupervised clothing-image generation | `generative_model.ipynb` | Fashion-MNIST |
| [Industry-Integrated AI Systems Synthesis](#7-industry-integrated-ai-systems-synthesis) | Building-energy evidence and HVAC operations support | Python prototype and presentation | BDG2 and UCI energy data |

## 1. AI Programming Foundations

Repository: [polarbeargo/ai-programming-foundations-project](https://github.com/polarbeargo/ai-programming-foundations-project)

Explores the UCI Iris dataset with a reproducible Python workflow for cleaning species labels, handling missing values, summarizing features, and visualizing species and correlation patterns. The project includes three visualizations and a discussion of findings and limitations. It prepares a classification workflow but does not train or evaluate a model.

The notebook is named ` data_workflow.ipynb` and should be run from the repository's `ai-programming-foundations-project/` directory so the relative Iris data path resolves correctly.

## 2. Conduct a Statistical Analysis Using Python

Directory: [Project: Conduct a Statistical Analysis Using Python](Project:%20Conduct%20a%20Statistical%20Analysis%20Using%20Python/)

- **Notebook:** [`analysis.ipynb`](Project:%20Conduct%20a%20Statistical%20Analysis%20Using%20Python/analysis.ipynb)
- **Summary:** [`module_summary.pdf`](Project:%20Conduct%20a%20Statistical%20Analysis%20Using%20Python/module_summary.pdf)
- **Environment:** [`requirements.txt`](Project:%20Conduct%20a%20Statistical%20Analysis%20Using%20Python/requirements.txt)

Explores the Portuguese bank's Bank Marketing records with descriptive statistics and visualizations. It also performs a chi-square test of independence between job category and term-deposit subscription. The test found a strong statistical association, but the notebook cautions that it does not demonstrate causation or establish independent observations.

## 3. Applied Machine Learning

Directory: [Project: Applied Machine Learning: Model Design, Training, and Performance Evaluation](Project:%20Applied%20Machine%20Learning:%20Model%20Design,%20Training,%20and%20Performance%20Evaluation/)

- **Notebook:** [`modeling.ipynb`](Project:%20Applied%20Machine%20Learning:%20Model%20Design,%20Training,%20and%20Performance%20Evaluation/modeling.ipynb)
- **Summary:** [`module_summary.pdf`](Project:%20Applied%20Machine%20Learning:%20Model%20Design,%20Training,%20and%20Performance%20Evaluation/module_summary.pdf)
- **Environment:** [`requirements.txt`](Project:%20Applied%20Machine%20Learning:%20Model%20Design,%20Training,%20and%20Performance%20Evaluation/requirements.txt)

Builds a class-weighted Random Forest baseline for predicting wine-quality scores from 11 physicochemical features. The held-out test set achieved 0.583 accuracy and 0.288 macro F1, with uneven performance across rare quality classes. Three repeated 4-fold cross-validation runs yielded mean accuracy 0.561 and mean macro F1 0.266.

## 4. Deep Learning Systems

Directory: [Project: Deep Learning Systems](Project:%20Deep%20Learning%20Systems/)

- **Notebook:** [`deep_learning.ipynb`](Project:%20Deep%20Learning%20Systems/deep_learning.ipynb)
- **Summary:** [`module_summary.pdf`](Project:%20Deep%20Learning%20Systems/module_summary.pdf)
- **Environment:** [`requirements.txt`](Project:%20Deep%20Learning%20Systems/requirements.txt)

Trains and compares CNN configurations for 10-class EuroSAT satellite land-cover classification. The baseline reached 67.93% held-out accuracy and 0.6589 macro F1 after five epochs; a lower-learning-rate configuration reached 64.22% accuracy and 0.6251 macro F1. Geographic structure may make random splits optimistic, and the comparison uses a single seed and split.

## 5. Agentic Workflows

Directory: [Project: Design of Autonomous and Semi-Autonomous Agentic Workflows](Project:%20Design%20of%20Autonomous%20and%20Semi-Autonomous%20Agentic%20Workflows/)

- **Notebook:** [`agentic_system.ipynb`](Project:%20Design%20of%20Autonomous%20and%20Semi-Autonomous%20Agentic%20Workflows/agentic_system.ipynb)
- **Architecture:** [`agent_architecture.svg`](Project:%20Design%20of%20Autonomous%20and%20Semi-Autonomous%20Agentic%20Workflows/agent_architecture.svg)
- **Summary:** [`module_summary.pdf`](Project:%20Design%20of%20Autonomous%20and%20Semi-Autonomous%20Agentic%20Workflows/module_summary.pdf)
- **Environment:** [`requirements.txt`](Project:%20Design%20of%20Autonomous%20and%20Semi-Autonomous%20Agentic%20Workflows/requirements.txt)

Implements a single semi-autonomous research-paper discovery assistant using a `smolagents` tool-calling agent and the Crossref API. It uses bounded search requests, metadata ranking, a maximum candidate count, and human verification. A live example returned five candidates for a workflow-governance topic, while also demonstrating that relevance and full-text verification remain human responsibilities.

## 6. Generative AI Applications

Directory: [Project: Generative AI Applications](Project:%20Generative%20AI%20Applications/)

- **Notebook:** [`generative_model.ipynb`](Project:%20Generative%20AI%20Applications/generative_model.ipynb)
- **Summary:** [`module_summary.pdf`](Project:%20Generative%20AI%20Applications/module_summary.pdf)
- **Environment:** [`requirements.txt`](Project:%20Generative%20AI%20Applications/requirements.txt)

Trains a convolutional Variational Autoencoder on Fashion-MNIST to learn a 16-dimensional latent representation and generate 28 x 28 clothing images. The five-epoch baseline reduced test loss from 282.64 to 241.39 per image. Generated samples vary in silhouette but often remain blurry or ambiguous, showing the limits of the compact pixel-wise reconstruction model.

## 7. Industry-Integrated AI Systems Synthesis

Directory: [Project: Industry-Integrated AI Systems Synthesis](Project:%20Industry-Integrated%20AI%20Systems%20Synthesis/)

- **Project README:** [`README.md`](Project:%20Industry-Integrated%20AI%20Systems%20Synthesis/README.md)
- **Technical design:** [`technical design document.md`](Project:%20Industry-Integrated%20AI%20Systems%20Synthesis/technical%20design%20document.md)
- **Summary:** [`module_summary.md`](Project:%20Industry-Integrated%20AI%20Systems%20Synthesis/module_summary.md) / [`module_summary.pdf`](Project:%20Industry-Integrated%20AI%20Systems%20Synthesis/module_summary.pdf)
- **Environment:** [`requirements.txt`](Project:%20Industry-Integrated%20AI%20Systems%20Synthesis/requirements.txt)

Combines public building-energy data, chronological forecasting, deterministic safety policy, and bounded LLM evidence orchestration. It uses separate public-data replays from Building Data Genome Project 2 and UCI Appliances Energy Prediction. The system never controls HVAC equipment and does not establish field readiness or comfort performance.

## Setup

The projects were developed with Python 3.13.5 on macOS. Use a separate virtual environment for each project. The requirements files pin tested packages but do not provide hashes or guarantee identical behavior on every operating system or Python release.

Clone the repository and run setup commands from its root:

```bash
git clone https://github.com/polarbeargo/Master-s-Degree-in-AI-Capstone.git
cd Master-s-Degree-in-AI-Capstone
```

### AI Programming Foundations

Clone the separate foundations repository and run the pinned environment setup:

```bash
git clone https://github.com/polarbeargo/ai-programming-foundations-project.git
cd ai-programming-foundations-project
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cd ai-programming-foundations-project
jupyter notebook
```

Open the notebook named ` data_workflow.ipynb` and run all cells. Keep the working directory at `ai-programming-foundations-project/` so `iris/iris.data` resolves correctly.

### Conduct a Statistical Analysis Using Python

```bash
python3.13 -m venv .venv-statistical
source .venv-statistical/bin/activate
python -m pip install --upgrade pip
python -m pip install -r 'Project: Conduct a Statistical Analysis Using Python/requirements.txt'
cd 'Project: Conduct a Statistical Analysis Using Python'
jupyter notebook analysis.ipynb
```

Run the notebook cells in order. The Bank Marketing data is bundled in `bank+marketing/`.

### Applied Machine Learning

```bash
python3.13 -m venv .venv-applied-ml
source .venv-applied-ml/bin/activate
python -m pip install --upgrade pip
python -m pip install -r 'Project: Applied Machine Learning: Model Design, Training, and Performance Evaluation/requirements.txt'
cd 'Project: Applied Machine Learning: Model Design, Training, and Performance Evaluation'
jupyter notebook modeling.ipynb
```

The notebook loads `winequality-white.csv` from this project directory.

### Deep Learning Systems

```bash
python3.13 -m venv .venv-deep-learning
source .venv-deep-learning/bin/activate
python -m pip install --upgrade pip
python -m pip install -r 'Project: Deep Learning Systems/requirements.txt'
cd 'Project: Deep Learning Systems'
jupyter notebook deep_learning.ipynb
```

The EuroSAT RGB archive or extracted dataset must remain under `data/eurosat_rgb/`. GPU acceleration is optional; training also runs on CPU.

### Agentic Workflows

```bash
python3.13 -m venv .venv-agentic
source .venv-agentic/bin/activate
python -m pip install --upgrade pip
python -m pip install -r 'Project: Design of Autonomous and Semi-Autonomous Agentic Workflows/requirements.txt'
cd 'Project: Design of Autonomous and Semi-Automonomous Agentic Workflows'
jupyter notebook agentic_system.ipynb
```

For a live model run, set `OPENAI_API_KEY` to a Vocareum-compatible key before starting Jupyter:

```bash
export OPENAI_API_KEY="<your-key>"
```

Keep the key out of notebooks, saved notebook output, `.env` files, Git, and submissions. Crossref lookup also requires network access.

### Generative AI Applications

```bash
python3.13 -m venv .venv-generative-ai
source .venv-generative-ai/bin/activate
python -m pip install --upgrade pip
python -m pip install -r 'Project: Generative AI Applications/requirements.txt'
cd 'Project: Generative AI Applications'
jupyter notebook generative_model.ipynb
```

The notebook uses the Fashion-MNIST IDX files under `data/fashion-mnist/`. PyTorch CPU execution is supported; the notebook does not require a GPU.

### Industry-Integrated AI Systems Synthesis

See the Industry-Integrated AI Systems Synthesis README for setup and execution instructions.

## Repository notes

- The notebooks, frozen requirements, PDFs, and synthesis tests provide the primary reproducibility record.
- Project results are task-specific demonstrations, not claims of production readiness or universal model performance.