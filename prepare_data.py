"""Build data/ for figures.ipynb.

EHRI extracts, the USAJobs postings table and the CALC pull are cut from the young-fed-hiring repo (argument 1), which
builds them from the public sources named in the README. One department's postings and the PMF finalist page are read
from the web here. Run: python prepare_data.py ../young-fed-hiring
"""
import sys, re, html, json, pathlib, urllib.request
import duckdb, pandas as pd, yaml

ROOT = pathlib.Path(__file__).resolve().parent
SRC = pathlib.Path(sys.argv[1]).resolve()
cfg = yaml.safe_load(open(ROOT / "config.yaml"))
P = cfg["postings"]
OUT = ROOT / "data"
OUT.mkdir(exist_ok=True)
con = duckdb.connect()

# New hires 2005 on: age, appointment type, series, pay plan, grade, occupational category. One row per combination, with a count.
con.execute(f"COPY (SELECT * FROM '{SRC}/data/extract/new_hires_grades.parquet') TO '{OUT}/new_hires.parquet' (FORMAT parquet, COMPRESSION zstd)")
# Pathways hires by month and type.
con.execute(f"""COPY (SELECT eff, pathways_group, sum(n) AS n FROM '{SRC}/data/extract/new_hires_history.parquet'
    WHERE pathways_group IS NOT NULL AND pathways_group <> '' GROUP BY ALL ORDER BY eff) TO '{OUT}/pathways_hires.parquet' (FORMAT parquet)""")

# USAJobs postings whose lowest grade is an entry grade on a GS-type pay plan, January through the window month of each year.
hp = pd.read_parquet(SRC / "data/usajobs_postings/postings.parquet")
hp = hp[hp.open_date.str[:4].astype(int).isin(P["years"]) & (hp.open_date.str[5:7].astype(int) <= P["window_last_month"])]
hp = hp.sort_values("source_file").drop_duplicates("control_number", keep="last")   # a reposted job can sit in two month files
E_ = cfg["ehri"]["entry"]
hp = hp[hp.pay_plan.isin(E_["pay_plans"]) & pd.to_numeric(hp.low_grade, errors="coerce").isin(E_["grades"])]
unpack = lambda key: (lambda s: [d[key] for d in json.loads(s)] if isinstance(s, str) and s else [])
hp = hp.assign(year=hp.open_date.str[:4].astype(int), series=hp.series_json.map(unpack("series")).str[0],
               paths=hp.paths_json.map(unpack("hiringPath")).map("|".join))
hp[["control_number", "year", "pay_plan", "low_grade", "series", "paths"]].to_parquet(OUT / "entry_grade_postings.parquet", index=False, compression="zstd")

# Every posting of one department in one year, from the pinned HuggingFace copy of the USAJobs historic API.
D = P["department"]
con.execute("INSTALL httpfs; LOAD httpfs;")
parts = []
for m in range(1, D["last_month"] + 1):
    url = f"hf://datasets/{P['hf_dataset']}@{P['revision']}/data/{D['year']}_{m:02d}.parquet"
    parts.append(con.execute(f"""SELECT usajobsControlNumber AS control_number, positionOpenDate AS open_date, hiringAgencyName AS agency,
        positionTitle AS title, payScale AS pay_plan, minimumGrade AS low_grade, hiringPaths AS paths_json
        FROM '{url}' WHERE hiringDepartmentName = '{D['name']}'""").df())
dp = pd.concat(parts)
assert dp.control_number.is_unique, "a posting appears in two month files"
dp = dp.assign(paths=dp.paths_json.map(unpack("hiringPath")).map("|".join)).drop(columns="paths_json")
dp.to_parquet(OUT / "department_postings.parquet", index=False)

# GSA CALC ceiling rates for labor categories asking for a bachelor's and zero or one year of experience.
pd.read_parquet(SRC / "data/calc/ba_entry_rates.parquet")[["idv_piid", "vendor_name", "labor_category", "current_price", "min_years_experience", "_timestamp"]] \
    .to_parquet(OUT / "calc_entry_rates.parquet", index=False)

# PMF finalists: the institution that issued each finalist's advanced degree. Names are not kept.
page = urllib.request.urlopen(urllib.request.Request(cfg["pmf"]["finalist_page"], headers={"User-Agent": "Mozilla/5.0"}), timeout=120).read().decode("utf-8", "replace")
rows = []
for body in re.findall(r"<table id=\"[^\"]+\"(.*?)</table>", page, re.S):
    for r in re.findall(r"<tr[^>]*>(.*?)</tr>", body, re.S):
        tds = [re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", "", x))).strip() for x in re.findall(r"<td[^>]*>(.*?)</td>", r, re.S)]
        if len(tds) >= 4:   # class, name, institution, degree, status
            rows.append(tds)
fin = pd.DataFrame([{"class_year": r[0], "institution": re.sub(r"&(\w);", r"&\1", r[2])} for r in rows])   # the page writes "A&M;" for "A&M"
fin = fin[fin.class_year == cfg["pmf"]["class_year"]]
fin.to_csv(OUT / "pmf_finalist_institutions.csv", index=False)
print({f.name: f.stat().st_size for f in sorted(OUT.iterdir())}, len(fin), "finalists listed")
