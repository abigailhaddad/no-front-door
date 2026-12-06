# No front door for new grads: the figures

The figures behind the numbers in the post. [`figures.ipynb`](figures.ipynb) reads the files in `data/` and the
parameters in [`config.yaml`](config.yaml) and draws every figure below. Each number is printed on its figure.
None is typed into the notebook or this README.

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

`prepare_data.py` builds `data/`. It cuts the EHRI, postings and CALC files from the `young-fed-hiring` repo, which
builds them from the sources above, and reads the department's postings and the PMF page from the web.

## Method

- New hires are EHRI's new-hire accession categories. Transfers between agencies are left out. Hires count in the
  month the action took effect.
- Entry-level means professional or administrative work (OPM's occupational category) at GS-5 through GS-9 on a GS-type
  pay plan (`ehri.entry`).
- The accession files carry no occupational category before 2010. For those years a series gets the category most of
  its later hires carry. Park rangers are held to their current category in every year (`ehri.series_category_override`).
- The current year is compared with earlier years over the same months, January through the latest month in the data.
  Averages pool full calendar years (`ehri.pooled_years`).
- Each new hire gets one job type: student trainee series, entry-level professional, professional or administrative
  at the next grade, professional or administrative at other grades or pay plans, and otherwise OPM's occupational
  category.
- A posting is entry-level if its first series is professional or administrative and its lowest grade is GS-5 through GS-9.
  It is open to the public if it lists that hiring path, for students or recent graduates only if it lists one of
  those and not the public, and restricted otherwise.
- For the single department, a posting is "only" for a group (people inside the agency, students, recent graduates) when that group is the one hiring path it lists. Its
  entry grades include the FAA pay bands in `postings.department.entry_grades`.
- PMF finalists are counted by the institution that issued the advanced degree. Schools of the universities in
  `pmf.merge_prefixes` are counted together.
- CALC labor categories are counted once per contract and price.

## Weaknesses

- The latest months are undercounted. Agencies report some hires late.
- GS grade is a rough proxy for a job a new graduate could get. Some GS-5 to 9 hires are experienced people.
- Before 2010 the entry-level count rests on each series' later category. From 2006 to 2011 many Defense hires were on
  pay bands with no GS grade and are not in it.
- Schedule B permanent appointments are not a flag for the Federal Career Intern Program. Other authorities used the
  same appointment type.
- A posting is not a job. One posting can fill one position or many.
- The FAA pay bands treated as entry grades are our reading of which bands sit at about GS-5 to GS-7; FAA publishes no crosswalk, so no FAA band is counted for GS-8 or GS-9.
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
jupyter nbconvert --to notebook --execute --inplace figures.ipynb
```
To rebuild `data/`: `python prepare_data.py ../young-fed-hiring`.
