# No front door for new grads: the data, the figures and the numbers

Everything behind the post, in one repo. [`get_data.py`](get_data.py) builds `data/` from public sources.
[`figures.ipynb`](figures.ipynb) reads `data/` and the parameters in [`config.yaml`](config.yaml) and draws every figure
below; each number is printed on its figure. [`post_numbers.ipynb`](post_numbers.ipynb) computes every number in the
post's text, asserts it against the post's wording, and re-counts it a second way. The only numbers typed into a notebook are the asserts in `post_numbers.ipynb` that pin the post's wording
(for example "about a third" or a rounded count); everything else comes from `data/` and `config.yaml`. The repo does not depend on any other repo.

## Data

- **OPM EHRI accessions**, new hires only, from the mirror at
  [`impactproject/opm-ehri-data`](https://huggingface.co/datasets/impactproject/opm-ehri-data). `data/new_hires.parquet`
  has one row per combination of month, age bracket, appointment type, occupational series, pay plan, grade and
  occupational category, with a count. `data/pathways_hires.parquet` has OPM's Pathways flag by month.
- **USAJobs postings** from [`abigailhaddad/usajobs-scraping`](https://huggingface.co/datasets/abigailhaddad/usajobs-scraping)
  (the [USAJobs historic API](https://developer.usajobs.gov/api-reference/get-api-historicjoa)), pinned to one revision.
  `data/entry_grade_postings.parquet` is every posting on a GS-type pay plan whose lowest grade is an entry grade.
  `data/department_postings.parquet` is every posting of one department in one year.
- **GSA CALC ceiling rates** from the [CALC API](https://open.gsa.gov/api/dx-calc-api/): labor categories on GSA schedule
  contracts asking for a bachelor's degree and zero or one year of experience (`data/calc_entry_rates.parquet`).
- **PMF finalists**: the institution column of the finalist list on apply.pmf.gov, from the archived copy named in
  `config.yaml` (`data/pmf_finalist_institutions.csv`). Finalists' names are not kept.

`get_data.py` builds `data/` from those sources and nothing else. Each output is built only if its file is missing, so
delete a file to rebuild it. It downloads the monthly EHRI files named in `data/files_read.csv` to `data/raw/` (about
260 files; **not committed**, listed in `.gitignore`), groups them into the files above, reads the postings from the
pinned revision, and fetches the PMF page. Besides the files above it writes `data/new_hires_by_agency.parquet` (agency
subelement, series, pay plan, grade and category, for the footnote on one agency) and `data/new_hires_by_veteran.parquet`
(appointment type and veteran status), and `data/trainee_hires.parquet` (agency,
Pathways group and appointment type, for the long series of Pathways-group hires).

**CALC is a live snapshot.** The CALC API has no version pin: pulling it again takes a new snapshot, and the count and
median in the post can move. `get_data.py` pulls it only when `data/calc_entry_rates.parquet` is missing. The committed
file is the snapshot the post uses, and its pull time is in the `_timestamp` column. The EHRI and postings sources are
pinned (file list and dataset revision), so rebuilding them reproduces the same files.

## Checking the numbers

`post_numbers.ipynb` follows the post section by section, one code cell per claim. Each cell:

1. computes the number from `data/` with pandas;
2. asserts the post's wording about it ("barely", "about a third", "nearly half" and so on), so a change in the data
   that makes a sentence untrue stops the run;
3. re-counts it a second way and asserts the two agree exactly. Counts of hires are re-counted from the raw EHRI files in
   `data/raw/` with DuckDB SQL, without using the grouped files. Counts of postings are re-counted from the pinned
   HuggingFace month files, read over the network with DuckDB's JSON functions rather than the pandas path in
   `get_data.py`. The CALC figures are re-read and re-counted by DuckDB straight from the parquet file;
4. prints the number next to its source with `say(...)`.

Facts that come from outside the data (court rulings, GAO and MSPB reports, executive orders, company filings, the
Reuters report of the air traffic controller applications) are in `config.yaml` with their sources and are printed beside
the numbers. They are not checked against the sources by the notebook, and the Reuters page blocks automated fetches.
The notebook does check the PMF figures it quotes against the archived finalist list.

Running it needs `data/raw/` (run `get_data.py` first) and network access to HuggingFace for the postings checks.
HuggingFace sometimes answers 429 when many files are opened at once; the notebook waits and retries.

## Method

- New hires are EHRI's new-hire accession categories. Transfers between agencies are left out. Hires count in the
  month the action took effect.
- Entry-level means professional or administrative work (OPM's occupational category) at GS-5 or GS-7 on a GS-type
  pay plan (`ehri.entry`).
- The accession files carry no occupational category before 2010. For those years a series gets the category most of
  its later hires carry. Park rangers are held to their current category in every year (`ehri.series_category_override`).
- The current year is compared with earlier years over the same months, January through the latest month in the data.
  Averages pool full calendar years (`ehri.pooled_years`).
- Each new hire gets one job type: student trainee series, entry-level professional, professional or administrative
  at the next grade, professional or administrative at other grades or pay plans, and otherwise OPM's occupational
  category.
- The long Pathways-group series uses OPM's `pathways_group` field over the same months each year, and shows
  Schedule D appointments next to it. The career intern program's share divides a published count by OPM's
  new hires for the same fiscal year.
- A posting is entry-level if its first series is professional or administrative and its lowest grade is GS-5 or GS-7.
  It is open to the public if it lists that hiring path, for students or recent graduates only if it lists one of
  those and not the public, and restricted otherwise.
- For the single department, a posting is "only" for a group (people inside the agency, students, recent graduates) when that group is the one hiring path it lists. Its
  entry grades include the FAA pay bands in `postings.department.entry_grades`.
- PMF finalists are counted by the institution that issued the advanced degree. Schools of the universities in
  `pmf.merge_prefixes` are counted together.
- CALC labor categories are counted once per contract and price.

## Weaknesses

- The latest months are undercounted. Agencies report some hires late.
- OPM's `pathways_group` value for student trainees is almost never on Schedule D, the Pathways appointment type.
  The notebook shows counts with and without them.
- The published Pathways appointment count and the new hires counted here for the same fiscal year are different
  measures, and the gap between them is not reconciled.
- GS grade is a rough proxy for a job a new graduate could get. Some GS-5/7 hires are experienced people.
- Before 2010 the entry-level count rests on each series' later category. From 2006 to 2011 many Defense hires were on
  pay bands with no GS grade and are not in it.
- Schedule B permanent appointments are not a flag for the Federal Career Intern Program. Other authorities used the
  same appointment type.
- Category backfill: hires with no occupational category filed are left out of the entry-level counts from 2010 on. The
  notebook prints how many there are and checks that none of them is entry-level. Hires before 2010 depend on the
  backfill, and the second checks in `post_numbers.ipynb` can only re-count years where a category is filed.
- The veteran flag exists only for records in files from January 2010 on, so veteran shares start there.
- A posting is not a job. One posting can fill one position or many.
- The FAA pay bands treated as entry grades are our reading of which bands sit at about GS-5 to GS-7.
- The PMF list covers finalists who agreed to be listed, shows the graduate institution and not the undergraduate
  one, and is one class.
- CALC shows what contractors may bill, not how many people they employ.

## Figures

### Entry-level professional hires
![Entry-level professional hires by year](figures/entry_hires_by_year.png)
![Entry-level professional hires, same months](figures/entry_hires_same_months.png)

### What young people are hired into
![New hires per year by job type and age](figures/hires_by_job_type_and_age.png)
![Share of each age group's new hires by job type](figures/job_type_share_by_age.png)
![New hires on permanent appointments](figures/permanent_share_by_age.png)
![New hires aged 20 to 24 by grade](figures/hires_age_20_24_by_grade.png)
![New hires aged 20 to 24 by grade and appointment](figures/hires_age_20_24_by_grade_schedule_d.png)
![Management and program analysts hired at the entry grades](figures/entry_analyst_hires.png)

### Who may apply
![Entry-level postings by who may apply](figures/entry_postings_who_may_apply.png)
![One department's postings](figures/department_postings.png)

### The career intern program and Pathways
![Entry-level hires by appointment type](figures/entry_hires_by_appointment_type.png)
![Pathways hires by type](figures/pathways_hires_by_type.png)
![All Pathways hires](figures/pathways_hires_total.png)
![PMF finalists by graduate institution](figures/pmf_finalists_by_institution.png)

### Tech Force and contractors
![New hires under 25 at GS-14](figures/under25_gs14_by_year.png)
![Entry-level contract labor rates](figures/contract_entry_labor_rates.png)

## Reproduce
```bash
pip install -r requirements.txt
python get_data.py          # fills data/ (and data/raw/) for whatever is missing
jupyter nbconvert --to notebook --execute --inplace figures.ipynb
jupyter nbconvert --to notebook --execute --inplace post_numbers.ipynb
```

## Transcripts and coursework footnote

Separate from the two notebooks above. [`transcripts.ipynb`](transcripts.ipynb) computes how often one year's USAJobs ads
say coursework, transcripts or academic record count for anything beyond meeting minimum qualifications, and how
concentrated that is by hiring subagency. [`get_coursework_data.py`](get_coursework_data.py) builds its inputs from the
dataset revision pinned under `coursework` in `config.yaml`.

```bash
python get_coursework_data.py   # reads the year's text over the network; working files go to data/raw/coursework/
jupyter nbconvert --to notebook --execute --inplace transcripts.ipynb
```

Method: pattern rules on sentences from the qualification, requirement, evaluation, document and summary sections (not
major duties), then every distinct matched wording read by hand (`sources/coursework_hand_review_2024.csv`). Weaknesses:
the rules can miss phrasings; the unflagged sample in `sources/coursework_miss_check.csv` is too small to bound misses
below the rate found; it measures what ads say, not what hiring managers do; reposted jobs count each time; some matches
are agency template language that appears on every ad. OPM standards text in `sources/opm_qualification_standards.json`
is used to separate preferences copied from OPM.

## Archived sources

[`sources/`](sources/) holds saved copies of the outside documents behind the post's statements about the Federal Career Intern
Program, Pathways and the PMF program (executive orders, Federal Register rules, MSPB and GAO reports, news coverage; the PMF finalist
list is kept as institutions only, in `data/`, with no names), so what each said can be checked even if the page changes. `config.yaml` links each statement to its online source.
