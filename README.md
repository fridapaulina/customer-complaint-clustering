# Customer Complaint Case Types

Individual project in the course *Statistical Programming and Machine Learning* (unsupervised learning).

**Live app:** [https://customer-complaint-case-types.streamlit.app/]

## Problem

Companies receive thousands of customer complaints as free text. To staff correctly, train employees and route cases, they need to know what types of cases come in, but there is rarely time to read and label the texts by hand.

**Business question:** Can unsupervised learning find natural case types in customer complaints, without manual labelling, and identify which case types more often lead to the customer receiving relief?

## Key findings

- **K-means** grouped 101,373 complaints into **14 case types**, several of which cut across the regulator's own product categories.
- The chance of relief differs clearly between case types (chi-square p < 0.001, Cramér's V = 0.188): **highest** for unauthorized card charges (30 %), **lowest** for mortgages (4 %).
- Complaints citing laws, often written from templates, **rarely** lead to relief (11 %).
- A spike in January 2023 coincides with the CFPB's order against Wells Fargo in December 2022.
- Three methods were compared: **K-means, LDA and HDBSCAN**. K-means was chosen because it finds the most new case types (lowest similarity to the existing product categories), gives every complaint a case type and can classify new complaints.

## VG scope

| VG requirement | Where |
|---|---|
| App for an end user | `app/app.py`, live link above |
| External data | Wells Fargo enforcement action explaining the January 2023 spike – `01_eda.ipynb`, section 3.2 |
| Compare methods and justify the choice | `03_lda.ipynb`, `04_hdbscan.ipynb`, `05_conclusions.ipynb` section 1 |
| Deep analysis / feature importance | Decision tree explaining the clusters – `05_conclusions.ipynb` section 2 |
| Advanced experiment beyond the course | Sentence embeddings + UMAP + HDBSCAN – `04_hdbscan.ipynb` |

VG sections are also marked **[VG]** in the notebooks.

## How to run

1. **Install** (see below) and **download the data** into `data/`.
2. **Run the notebooks in order**, 01 → 05. Each notebook starts by reading the checkpoint file saved by the previous one, so they can also be run one at a time once the earlier ones have been run.
3. **Run the app** with `streamlit run app/app.py` (works without the data, see below).

### Data

**Source:** [CFPB Consumer Complaint Database – Narratives Archive](https://www.consumerfinance.gov/foia-requests/foia-electronic-reading-room/cfpb-consumer-complaint-database-narratives-archive/), the US Consumer Financial Protection Bureau's open database of complaints about financial products.

The data is not in the repository because of its size.

1. Download **CCDB Export November 2022 through August 2023** from the link above.
2. Put the zip file in the `data/` folder. Do **not** unzip it.

The file is named `CCDB_Export_4_November_2022_through_August_2023.zip`. Data retrieved 2026-11-02.

### Installation

Requires Python 3.10 or later.

```
git clone https://github.com/fridapaulina/customer-complaint-clustering.git
cd customer-complaint-clustering

python -m venv .venv
source .venv/Scripts/activate    # Windows (Git Bash)
.venv\Scripts\activate           # Windows (PowerShell/cmd)
source .venv/bin/activate        # Mac/Linux

pip install -r requirements.txt
```

`04_hdbscan.ipynb` downloads the embedding model `all-MiniLM-L6-v2` (about 90 MB) from Hugging Face the first time it runs.

## Notebooks

All notebooks are in `notebooks/` and must be run from that folder (Jupyter and VS Code do this by default). Shared settings and helper functions (text cleaning, stop words, statistics) are in `notebooks/functions.py`, so every method uses exactly the same preprocessing.

| Notebook | Content | Reads | Saves (checkpoint) | Run time |
|---|---|---|---|---|
| `01_eda.ipynb` | Loading, cleaning, EDA, statistical test | raw zip file | `complaints_clean.parquet` | 3–5 min |
| `02_kmeans.ipynb` | TF-IDF, LSA, choosing k, K-means, chi-square test, stability on unseen months, app files | `complaints_clean.parquet` | `complaints_kmeans.parquet`, `app/resources/` | 5–10 min |
| `03_lda.ipynb` | Bag of Words, topic modelling with LDA, comparison with K-means | `complaints_kmeans.parquet` | `complaints_lda.parquet` | 5–10 min |
| `04_hdbscan.ipynb` | Sentence embeddings, UMAP, HDBSCAN, comparison of all methods | `complaints_lda.parquet` | `sample_hdbscan.parquet` | 8–15 min first time |
| `05_conclusions.ipynb` | Choice of method, decision tree interpretation, summary of choices, conclusions | `complaints_kmeans.parquet` | – | a few min |

Checkpoints are saved as **Parquet** instead of CSV: the files are several times smaller, faster to read, and keep data types such as dates.

### Data leakage

- The outcome (`received_relief`) is **never** used to fit any clustering model, only to evaluate the case types afterwards.
- The decision tree in `05_conclusions.ipynb` is fitted on a training split only; TF-IDF is inside the pipeline so the test texts are never seen during fitting.
- `02_kmeans.ipynb` section 5 fits the whole K-means pipeline on Nov 2022 – Jun 2023 only and tests it on Jul – Aug 2023.

## The app

Three tabs:
- **Classify a complaint:** paste a complaint and get its case type, key words, relief rate and similar complaints.
- **Overview:** complaints and relief rates per case type, a heatmap of case type by product, and trends over time, filterable by product and company.
- **About the case types:** a description of all 14 case types and a non-technical explanation of the model.

The trained model and small summary files are saved in `app/resources/` by `02_kmeans.ipynb`, so the app runs straight from the repository without downloading the data:

```
streamlit run app/app.py
```

`app/requirements.txt` lists only the packages the app needs, with pinned versions (used by Streamlit Cloud).

## Methods

- **Preprocessing:** text cleaning (masking, amounts, punctuation), custom stop words (company names, generic complaint words)
- **Representation:** TF-IDF, LSA (TruncatedSVD), Bag of Words, sentence embeddings
- **Clustering:** K-means, LDA, UMAP + HDBSCAN
- **Evaluation:** silhouette score, elbow method, Adjusted Rand Index, stability on unseen months, manual review
- **Statistics:** Mann-Whitney U with rank-biserial r, chi-square test with Cramér's V
- **Interpretation:** decision tree with feature importance

## Project structure

```
customer-complaint-clustering/
├── .streamlit/config.toml   ← app theme
├── app/
│   ├── app.py               ← Streamlit app
│   ├── requirements.txt     ← packages for the app only (used by Streamlit Cloud)
│   └── resources/           ← trained model and summary data (created by 02_kmeans)
├── data/                    ← raw data and checkpoints (not in the repository)
├── notebooks/
│   ├── functions.py         ← shared settings and helper functions
│   └── 01–05 *.ipynb        ← run in order
├── README.md
└── requirements.txt         ← packages for the whole project
```

## Limitations

- Only complaints where the consumer chose to publish their text are included (39 %).
- The data covers US financial products, November 2022 – August 2023. Credit reporting complaints were excluded.
- "Received relief" shows how the company closed the case, not whether the customer was actually right.

See `05_conclusions.ipynb` for the full conclusions and limitations.
