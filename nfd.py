"""Shared code for post_numbers.ipynb and figures.ipynb: config, formatters, the new-hires table, and the raw-file DuckDB view."""
import pathlib
import types

import duckdb
import numpy as np
import pandas as pd
import yaml
from IPython.display import Markdown, display

ROOT = pathlib.Path(__file__).resolve().parent


# ---- formatters -------------------------------------------------------------------------------------------------
def say(s):
    """Show a markdown string in the notebook."""
    display(Markdown(s))


def n(x):
    """12345.6 -> '12,346'."""
    return f"{round(float(x)):,}"


def about(x, step=100):
    """Round to the nearest `step`, with commas."""
    return f"{round(float(x) / step) * step:,}"


def pct(x, d=0):
    """12.345 -> '12%' (or '12.3%' with d=1)."""
    return f"{float(x):.{d}f}%"


def sql_in(xs):
    """A python list as the inside of a SQL IN (...)."""
    return ", ".join(repr(str(x)) for x in xs)


def month_name(m):
    """3 -> 'March'."""
    return pd.Timestamp(f"2000-{m:02d}-01").strftime("%B")


def assert_matches(grouped, raw, msg):
    """The repeated second check: a count from the grouped files must equal the same count from the raw files."""
    assert tuple(np.ravel(grouped)) == tuple(np.ravel(raw)), msg


# ---- config -----------------------------------------------------------------------------------------------------
def load_config():
    """config.yaml as a dict."""
    return yaml.safe_load(open(ROOT / "config.yaml"))


# ---- the new-hires table ----------------------------------------------------------------------------------------
def add_category(g, override):
    """Occupational category as filed; files before 2010 file none, so those hires get the category most of their
    series' later hires carry; then the config overrides. Adds `category` and `category_filed` to g."""
    filed = g.occupational_category_code.fillna("").str.strip().replace("", np.nan)
    usual = g[filed.notna()].groupby(["occupational_series_code", filed[filed.notna()]]).n.sum().reset_index() \
        .sort_values("n").drop_duplicates("occupational_series_code", keep="last").set_index("occupational_series_code").occupational_category_code
    g["category"] = filed.fillna(g.occupational_series_code.map(usual))
    g["category_filed"] = filed
    for s_, c_ in override.items():
        g.loc[g.occupational_series_code == s_, ["category", "category_filed"]] = c_


def load_new_hires(cfg):
    """data/new_hires.parquet with the derived columns: cy, mo, fy, age_group, gr, category, entry, perm, u25, u30."""
    E, EN = cfg["ehri"], cfg["ehri"]["entry"]
    age = {a: k for k, v in E["age_groups"].items() for a in v}
    ovr = {str(k): v for k, v in (E.get("series_category_override") or {}).items()}
    g = pd.read_parquet(ROOT / "data/new_hires.parquet")
    g["cy"] = g.eff.str[:4].astype(int); g["mo"] = g.eff.str[4:6].astype(int); g["fy"] = g.cy + (g.mo >= 10).astype(int)
    g["age_group"] = g.age_bracket.map(age).fillna("Unknown")
    g["gr"] = pd.to_numeric(g.grade, errors="coerce")
    add_category(g, ovr)
    g["entry"] = g.category.isin(EN["categories"]) & g.pay_plan_code.isin(EN["pay_plans"]) & g.gr.isin(EN["grades"])
    g["perm"] = g.appointment_type_code.isin(E["permanent_appointment_codes"])
    g["u25"] = g.age_group.eq("Under 25"); g["u30"] = g.age_group.isin(["Under 25", "25-29"])
    return g


# ---- raw files through DuckDB -----------------------------------------------------------------------------------
def cat_sql(ovr):
    """SQL for the occupational category with the series overrides applied."""
    return "CASE " + " ".join(f"WHEN occupational_series_code = '{k}' THEN '{v}'" for k, v in ovr.items()) + " ELSE occupational_category_code END"


def raw_connection(cfg, files):
    """A DuckDB connection with a `raw` view over the accession files, new hires only (same categories as the grouped files)."""
    paths = [str(ROOT / "data/raw" / f) for f in files]
    con = duckdb.connect()
    con.execute("SET enable_progress_bar = false")
    con.execute(f"""CREATE VIEW raw AS SELECT *, cast(substr(cast(personnel_action_effective_date_yyyymm AS varchar), 1, 4) AS int) AS cy,
    cast(substr(cast(personnel_action_effective_date_yyyymm AS varchar), 5, 2) AS int) AS mo, cast("count" AS bigint) AS cnt
    FROM read_parquet({paths!r}, union_by_name=true)
    WHERE accession_category_code IN ({sql_in(cfg['ehri']['new_hire_categories'])})""")
    return con


def load(raw=True):
    """Everything both notebooks share, as one namespace `d`: config pieces, the new-hires table `g`, window constants,
    and (raw=True) the DuckDB connection `con` with the SQL snippets used by the second checks."""
    d = types.SimpleNamespace()
    d.cfg = cfg = load_config()
    d.E, d.POL, d.F, d.A = cfg["ehri"], cfg["policy"], cfg["policy"]["fcip"], cfg["atc"]
    d.EN, d.PO = d.E["entry"], cfg["postings"]
    d.P0, d.P1 = d.E["pooled_years"]; d.POOL = f"{d.P0}–{d.P1}"; d.NY = d.P1 - d.P0 + 1
    d.Y0, d.Y1 = d.E["compare_years"][0], d.E["compare_years"][-1]
    d.OVR = {str(k): v for k, v in (d.E.get("series_category_override") or {}).items()}
    d.PERM = d.E["permanent_appointment_codes"]
    d.GSL, d.TOP = d.E["gs_like_pay_plans"], max(d.EN["grades"])   # GS-type pay plans; the top entry grade
    d.GY = d.E["grade_chart"]["year"]   # the year of the 20-24 by-grade chart the post shows
    d.gb, d.SD = d.E["trainee"]["grade_age_bracket"], d.E["trainee"]["schedule_d_codes"]
    d.files = pd.read_csv(ROOT / "data/files_read.csv").file
    d.g = g = load_new_hires(cfg)
    d.LAST = g.cy.max(); d.WM = g.loc[g.cy.eq(d.LAST), "mo"].max()    # the latest year in the files and its latest month
    d.WINDOW = "January-" + month_name(d.WM)
    assert d.LAST == d.Y1, "the latest year in the files is not the last compare year"
    if raw:
        d.con = raw_connection(cfg, d.files)
        EN, E = d.EN, d.E
        d.entry_sql = (f"({cat_sql(d.OVR)}) IN ({sql_in(EN['categories'])}) AND pay_plan_code IN ({sql_in(EN['pay_plans'])})"
                       f" AND try_cast(grade AS int) IN ({', '.join(map(str, EN['grades']))})")
        d.u25_sql = f"upper(trim(age_bracket)) IN ({sql_in(E['age_groups']['Under 25'])})"
        d.age_case = "CASE " + " ".join(f"WHEN upper(trim(age_bracket)) IN ({sql_in(v)}) THEN '{k}'" for k, v in E["age_groups"].items()) + " END"
    return d
