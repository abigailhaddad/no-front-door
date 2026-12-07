"""Build data/ from the public sources. Run: python get_data.py

Each output is built only if it is missing; delete a file to rebuild it. Every source is pinned except GSA CALC, a live API:
- OPM EHRI accession files from the HuggingFace mirror named in config.yaml (ehri.hf_dataset): exactly the monthly files listed
  in data/files_read.csv, downloaded to data/raw/ (not committed; post_numbers.ipynb re-counts from them as a second check).
- USAJobs historic postings from the HuggingFace copy of the USAJobs historic API, at the revision in config.yaml (postings.revision).
- GSA CALC ceiling rates from the CALC API. Rebuilding calc_entry_rates.parquet takes a new snapshot, so the post's numbers can move.
- PMF finalists from the archived apply.pmf.gov page in config.yaml.
"""
import re, html, json, time, pathlib, urllib.request, urllib.error
import duckdb, pandas as pd, yaml

ROOT = pathlib.Path(__file__).resolve().parent
cfg = yaml.safe_load(open(ROOT / "config.yaml"))
E, P = cfg["ehri"], cfg["postings"]
OUT, RAW = ROOT / "data", ROOT / "data/raw"
RAW.mkdir(parents=True, exist_ok=True)
con = duckdb.connect()
sql_list = lambda xs: ", ".join("'" + str(x).replace("'", "''") + "'" for x in xs)
unpack = lambda key: (lambda s: [d[key] for d in json.loads(s)] if isinstance(s, str) and s else [])

def fetch(url, dest, tries=6):
    for i in range(1, tries + 1):
        try:
            urllib.request.urlretrieve(url, dest); return
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503, 504) and i < tries: time.sleep(20 * i)
            else: raise

def build(name, make):
    if not (OUT / name).exists():
        make(OUT / name); print("built", name)

# ---- OPM EHRI accessions ----
files = pd.read_csv(OUT / "files_read.csv").file
for f in files:
    if not (RAW / f).exists():
        fetch(f"https://huggingface.co/datasets/{E['hf_dataset']}/resolve/main/accessions/{f}", RAW / f); time.sleep(1)
src = f"read_parquet({[str(RAW / f) for f in files]!r}, union_by_name=true)"
new = f"accession_category_code IN ({sql_list(E['new_hire_categories'])})"

# New hires 2005 on: age, appointment type, series, pay plan, grade, occupational category. One row per combination, with a count.
build("new_hires.parquet", lambda o: con.execute(f"""COPY (SELECT personnel_action_effective_date_yyyymm AS eff, upper(trim(age_bracket)) AS age_bracket,
    appointment_type_code, occupational_series_code, any_value(occupational_series) AS occupational_series, pay_plan_code, grade,
    occupational_category_code, sum(CAST("count" AS INTEGER)) AS n FROM {src} WHERE {new} GROUP BY ALL ORDER BY eff)
    TO '{o}' (FORMAT parquet, COMPRESSION zstd)"""))
# Pathways hires by month and type.
build("pathways_hires.parquet", lambda o: con.execute(f"""COPY (SELECT personnel_action_effective_date_yyyymm AS eff, pathways_group,
    sum(CAST("count" AS INTEGER)) AS n FROM {src} WHERE {new} AND pathways_group IS NOT NULL AND pathways_group <> ''
    GROUP BY ALL ORDER BY eff) TO '{o}' (FORMAT parquet)"""))
# New hires by agency subelement, from agency_first_year on.
build("new_hires_by_agency.parquet", lambda o: con.execute(f"""COPY (SELECT personnel_action_effective_date_yyyymm AS eff, agency_subelement,
    occupational_series_code, pay_plan_code, grade, occupational_category_code, sum(CAST("count" AS INTEGER)) AS n FROM {src}
    WHERE {new} AND personnel_action_effective_date_yyyymm >= '{E['agency_first_year']}01' GROUP BY ALL ORDER BY eff)
    TO '{o}' (FORMAT parquet, COMPRESSION zstd)"""))
# New hires by appointment type and veteran status (OPM files carry veteran status from 2010).
build("new_hires_by_veteran.parquet", lambda o: con.execute(f"""COPY (SELECT personnel_action_effective_date_yyyymm AS eff, appointment_type_code,
    veteran_indicator, sum(CAST("count" AS INTEGER)) AS n FROM {src} WHERE {new} GROUP BY ALL ORDER BY eff) TO '{o}' (FORMAT parquet)"""))

# New hires by agency, Pathways group and appointment type, from trainee.first_year on.
build("trainee_hires.parquet", lambda o: con.execute(f"""COPY (SELECT personnel_action_effective_date_yyyymm AS eff, agency_code,
    agency_subelement_code, coalesce(upper(trim(pathways_group)), '') AS pathways_group, appointment_type_code,
    sum(CAST("count" AS INTEGER)) AS n FROM {src} WHERE {new} AND personnel_action_effective_date_yyyymm >= '{E['trainee']['first_year']}01'
    GROUP BY ALL ORDER BY ALL) TO '{o}' (FORMAT parquet, COMPRESSION zstd)"""))

# ---- USAJobs postings ----
con.execute("INSTALL httpfs; LOAD httpfs;")
hf = lambda y, m: f"hf://datasets/{P['hf_dataset']}@{P['revision']}/data/{y}_{m:02d}.parquet"

def entry_grade_postings(o):
    """Postings whose lowest grade is an entry grade on a GS-type pay plan, January through the window month of each year."""
    hp = pd.concat([con.execute(f"""SELECT usajobsControlNumber AS control_number, positionOpenDate AS open_date, payScale AS pay_plan,
        minimumGrade AS low_grade, jobCategories AS series_json, hiringPaths AS paths_json, '{y}_{m:02d}' AS source_file FROM '{hf(y, m)}'""").df()
        for y in P["years"] for m in range(1, P["window_last_month"] + 1)])
    hp = hp[hp.open_date.str[:4].astype(int).isin(P["years"]) & (hp.open_date.str[5:7].astype(int) <= P["window_last_month"])]
    hp = hp.sort_values("source_file").drop_duplicates("control_number", keep="last")   # a reposted job can sit in two month files
    hp = hp[hp.pay_plan.isin(E["entry"]["pay_plans"]) & pd.to_numeric(hp.low_grade, errors="coerce").isin(E["entry"]["grades"])]
    hp = hp.assign(year=hp.open_date.str[:4].astype(int), series=hp.series_json.map(unpack("series")).str[0],
                   paths=hp.paths_json.map(unpack("hiringPath")).map("|".join))
    hp[["control_number", "year", "pay_plan", "low_grade", "series", "paths"]].to_parquet(o, index=False, compression="zstd")
build("entry_grade_postings.parquet", entry_grade_postings)

def department_postings(o):
    """Every posting of one department in one year."""
    D = P["department"]
    dp = pd.concat([con.execute(f"""SELECT usajobsControlNumber AS control_number, positionOpenDate AS open_date, hiringAgencyName AS agency,
        positionTitle AS title, payScale AS pay_plan, minimumGrade AS low_grade, hiringPaths AS paths_json
        FROM '{hf(D['year'], m)}' WHERE hiringDepartmentName = '{D['name']}'""").df() for m in range(1, D["last_month"] + 1)])
    assert dp.control_number.is_unique, "a posting appears in two month files"
    dp.assign(paths=dp.paths_json.map(unpack("hiringPath")).map("|".join)).drop(columns="paths_json").to_parquet(o, index=False)
build("department_postings.parquet", department_postings)

# ---- GSA CALC: labor categories asking for a bachelor's and zero or one year of experience ----
def calc(o):
    CA = cfg["calc"]
    def get(filters, extra):
        q = "&".join(f"filter={f}" for f in filters) + extra
        for i in range(1, 7):
            try:
                with urllib.request.urlopen(CA["api"] + "?" + q, timeout=60) as r: return json.load(r)
            except urllib.error.HTTPError:
                if i == 6: raise
                time.sleep(20 * i)
    count = lambda f: get(f, "&page_size=1")["aggregations"]["wage_stats"]["count"]
    parts = []
    for exp in CA["min_years_experience"]:
        base = [f"education_level:{CA['education_level']}", f"min_years_experience:{exp}"]
        got = 0
        for sl in [base + [f"business_size:{b}"] for b in ("S", "O")]:   # split by business size to stay under the API's window
            expect = count(sl); assert expect <= CA["max_window"], f"{sl} has {expect} rows; split it further"
            rows, page = [], 1
            while hits := get(sl, f"&ordering=id&page_size={CA['page_size']}&page={page}")["hits"]["hits"]:
                rows += [h["_source"] for h in hits]; page += 1; time.sleep(0.3)
            assert len(rows) == expect == len({r["id"] for r in rows}), f"{sl}: incomplete or duplicated pull"
            parts.append(pd.DataFrame(rows)); got += len(rows)
        assert got == count(base), "business-size slices don't add up to the total"
    pd.concat(parts)[["idv_piid", "vendor_name", "labor_category", "current_price", "min_years_experience", "_timestamp"]].to_parquet(o, index=False)
build("calc_entry_rates.parquet", calc)

# ---- PMF finalists: the institution that issued each finalist's advanced degree. Names are not kept. ----
def pmf(o):
    page = urllib.request.urlopen(urllib.request.Request(cfg["pmf"]["finalist_page"], headers={"User-Agent": "Mozilla/5.0"}), timeout=120).read().decode("utf-8", "replace")
    rows = []
    for body in re.findall(r"<table id=\"[^\"]+\"(.*?)</table>", page, re.S):
        for r in re.findall(r"<tr[^>]*>(.*?)</tr>", body, re.S):
            tds = [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", x))).strip() for x in re.findall(r"<td[^>]*>(.*?)</td>", r, re.S)]
            if len(tds) >= 4:   # class, name, institution, degree, status
                rows.append(tds)
    fin = pd.DataFrame([{"class_year": r[0], "institution": re.sub(r"&(\w);", r"&\1", r[2])} for r in rows])   # the page writes "A&M;" for "A&M"
    fin[fin.class_year == cfg["pmf"]["class_year"]].to_csv(o, index=False)
build("pmf_finalist_institutions.csv", pmf)
print({f.name: f.stat().st_size for f in sorted(OUT.iterdir()) if f.is_file()})
