# No front door for new grads

The data, figures and checks behind the post. Every number in the post comes from this repo.

## Data

- **OPM EHRI accessions** (new hires), from the mirror at [`impactproject/opm-ehri-data`](https://huggingface.co/datasets/impactproject/opm-ehri-data). The monthly files used are listed in `data/files_read.csv`.
- **USAJobs postings**, from [`abigailhaddad/usajobs-scraping`](https://huggingface.co/datasets/abigailhaddad/usajobs-scraping), pinned to one revision in `config.yaml`.
- **PMF finalists**, institution only, from the archived apply.pmf.gov page named in `config.yaml`. Names are not kept.

Outside facts (court rulings, GAO and MSPB reports, executive orders, company filings) are in `config.yaml` with their sources. Saved copies of government documents are in `sources/`.

## What's here

| | |
|---|---|
| `get_data.py` | Builds `data/` from the sources above. Each file is built only if missing. |
| `nfd.py`, `claims.py`, `plots.py` | The code behind the two notebooks: `nfd.py` loads the data and config and builds the raw-file DuckDB view; `claims.py` has one function per number in the post; `plots.py` one per figure. |
| `figures.ipynb` | Draws every figure from `data/` and `config.yaml`. |
| `post_numbers.ipynb` | Computes every number in the post, asserts the post's wording against it, and re-counts it a second way from the raw files. |
| `transcripts.ipynb`, `get_coursework_data.py` | The transcripts and coursework footnote. |
| `authority_3115/` | Counts 2024 USAJobs ads that cite 5 U.S.C. 3115. A lower bound: an ad that uses the authority without naming it is not counted. |
| `config.yaml` | Every definition and parameter. Nothing is typed into the code except the asserts in `claims.py` that pin the post's wording. |

## Reproduce

```bash
pip install -r requirements.txt
python get_data.py      # fills data/ (and data/raw/, not committed) for whatever is missing
jupyter nbconvert --to notebook --execute --inplace figures.ipynb
jupyter nbconvert --to notebook --execute --inplace post_numbers.ipynb
```

`post_numbers.ipynb` needs `data/raw/` and network access to Hugging Face, which sometimes answers 429 or times out. Re-run if it does.

## Definitions

- **New hire:** an EHRI accession in the new-hire categories. Transfers between agencies are left out. Hires count in the month the action took effect.
- **Entry-level:** professional or administrative work (OPM's occupational category) at GS-5 or GS-7 on a GS-type pay plan.
- **Entry-level posting:** its first series is professional or administrative and its lowest advertised grade is GS-5 or GS-7.
- **Same-months comparisons:** the current year is compared with earlier years over January through the latest month in the data.

The full parameters are in `config.yaml`.

## Caveats

- The latest months are undercounted, because agencies report some hires late.
- Accession files before 2010 have no occupational category. Those years use each series' later category.
- GS grade is a rough proxy for a job a new graduate could get.
- A posting is not a job. One posting can fill one position or many.
- The veteran flag exists only from January 2010.
