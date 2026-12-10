"""One function per claim in the post. Each computes the number from data/, asserts the post's wording against it,
re-counts it from the raw files with DuckDB (the "second check"), and prints it with say(). Used by post_numbers.ipynb.
Every function takes `d`, the namespace from nfd.load()."""
import time

import duckdb
import numpy as np
import pandas as pd
from IPython.display import display

import nfd
from nfd import ROOT, about, assert_matches, n, pct, say, sql_in


# ---- helpers shared by several claims ---------------------------------------------------------------------------
def retry(fn, tries=8):
    """HuggingFace answers 429 when many files are opened at once: wait and try again."""
    for i in range(1, tries + 1):
        try:
            return fn()
        except duckdb.HTTPException:
            if i == tries: raise
            time.sleep(30 * i)


def hf_url(d, yy, mm):
    """The pinned USAJobs month file on HuggingFace."""
    return f"hf://datasets/{d.PO['hf_dataset']}@{d.PO['revision']}/data/{yy}_{mm:02d}.parquet"


def pooled(d):
    """New hires in the pooled years."""
    return d.g[d.g.cy.between(d.P0, d.P1)]


def split_paths(series):
    """'A|B' -> ['A', 'B'] (empty pieces dropped)."""
    return series.str.split("|").map(lambda ps: [q for q in ps if q])


# ---- the data ---------------------------------------------------------------------------------------------------
def data_coverage(d):
    """Which files the numbers cover; grouped file and raw files agree on total new hires; the no-category caveat."""
    g, con, files = d.g, d.con, d.files
    # Reconcile: the grouped file holds every raw new-hire record, in every month.
    rt = con.execute("SELECT sum(cnt) FROM raw").fetchone()[0]
    assert rt == g.n.sum() and con.execute("SELECT count(DISTINCT personnel_action_effective_date_yyyymm) FROM raw").fetchone()[0] == g.eff.nunique(), "grouped file and raw files disagree on total new hires"
    # Category caveat: how many new hires have no occupational category filed, 2010 on, and how many of them could be entry-level?
    nc = g[g.category_filed.isna() & g.cy.ge(2010)]
    say(f"""EHRI accession files through `{files.max()}` ({len(files)} files; {n(rt)} new-hire records in total, grouped file and raw files agree). "This year" is {d.WINDOW} {d.Y1}, compared with the same months of earlier years.

Category caveat: files before 2010 file no occupational category (those years get each series' usual category, as in `figures.ipynb`). From 2010 on,
{n(nc.n.sum())} new hires have none filed ({", ".join(f"{y}: {n(v)}" for y, v in nc.groupby("cy").n.sum().items())}); the backfill finds a category for none of them that makes them entry-level
({n(nc.loc[nc.entry, "n"].sum())} entry-level hires among them).""")
    assert nc.entry.sum() == 0, "a hire with no filed category counts as entry-level"


# ---- Duffy and air traffic controllers --------------------------------------------------------------------------
def duffy_and_gao(d):
    """Duffy's application count and GAO's controller-trainee figures, quoted from config."""
    A = d.A
    say(f"""Duffy: {n(A['duffy_applications'])} applied in the first {A['duffy_applications_hours']} hours ({A['duffy_source']}).

GAO: about {n(A['applications_per_posting'])} applications per controller trainee posting; about {A['share_completing_pct']}% of applicants
qualify for and complete training; certification takes {A['years_to_certify']} years. Sources: {A['gao_report']}; {A['gao_blog']}.""")


# ---- The government barely hires for entry-level white-collar jobs ----------------------------------------------
def entry_hires_per_year(d):
    """Post: the government hired about N people a year into entry-level professional and administrative jobs, a small share of new hires.
    Returns the pooled-years table and the yearly average."""
    g, con, P0, P1, NY = d.g, d.con, d.P0, d.P1, d.NY
    p = pooled(d)
    ent_all = p.loc[p.entry, "n"].sum() / NY; ent_share = 100 * p.loc[p.entry, "n"].sum() / p.n.sum()
    # Second check, from the raw files: the same definition in SQL.
    rr_ = con.execute(f"""SELECT sum(cnt) FILTER (WHERE {d.entry_sql}) AS entry, sum(cnt) AS total FROM raw WHERE cy BETWEEN {P0} AND {P1}""").fetchone()
    assert_matches(rr_, (p.loc[p.entry, "n"].sum(), p.n.sum()), "grouped file and raw files disagree")
    ent_raw, share_raw = rr_[0] / NY, 100 * rr_[0] / rr_[1]
    assert ent_share < 10, "'barely hires' no longer holds"
    say(f"""In {d.POOL} the government hired about {about(ent_all)} people a year ({n(ent_all)}) into professional and administrative jobs
at GS-5 or GS-7, {pct(ent_share)} of its new hires ({pct(ent_share, 1)}). Extract check: {n(ent_raw)} a year, {pct(share_raw, 2)}.""")
    return p, ent_all


def _under25_raw_check(d, p, u, topc, pk):
    """Second check for the under-25 claims, from the raw files (UNSPECIFIED age left out of the permanent shares)."""
    con, P0, P1, E, PERM = d.con, d.P0, d.P1, d.E, d.PERM
    ut = u.n.sum()
    r6 = con.execute(f"""SELECT sum(cnt) AS u25, sum(cnt) FILTER (WHERE ({nfd.cat_sql(d.OVR)}) = 'T') AS tech, sum(cnt) FILTER (WHERE {d.entry_sql}) AS entry FROM raw
    WHERE cy BETWEEN {P0} AND {P1} AND {d.u25_sql}""").fetchone()
    assert_matches(r6, (ut, u.loc[u.category.eq("T"), "n"].sum(), u.loc[u.entry, "n"].sum()), "raw and grouped file disagree on under-25 job types")
    topr = con.execute(f"""SELECT occupational_series_code AS s, sum(cnt) AS n FROM raw WHERE cy BETWEEN {P0} AND {P1} AND {d.u25_sql} AND ({nfd.cat_sql(d.OVR)}) = 'T'
    GROUP BY 1 ORDER BY 2 DESC LIMIT 3""").df()
    assert list(topr.s) == list(topc.index) and list(topr.n) == list(topc.values), "raw and grouped file disagree on the biggest technician series"
    pr = con.execute(f"""SELECT {d.age_case} AS ag, sum(cnt) FILTER (WHERE appointment_type_code IN ({sql_in(PERM)})) AS perm, sum(cnt) AS n FROM raw
    WHERE cy BETWEEN {P0} AND {P1} AND {d.age_case} IS NOT NULL GROUP BY 1""").df().set_index("ag")
    pk_raw = 100 * pr.perm / pr.n
    assert (pk_raw.reindex(pk.index) == pk).all(), "raw and grouped file disagree on permanent shares"


def under25_job_types(d, p):
    """Post: a quarter of under-25 hires were technicians, only ~12% were in entry-level professional jobs, and only ~half were permanent (vs ~73% for 30 and over)."""
    g = d.g
    u = p[p.u25]; ut = u.n.sum()
    share_tech = 100 * u.loc[u.category.eq("T"), "n"].sum() / ut
    share_entry = 100 * u.loc[u.entry, "n"].sum() / ut
    sname = g.groupby(["occupational_series_code", "occupational_series"]).n.sum().reset_index().sort_values("n").drop_duplicates("occupational_series_code", keep="last").set_index("occupational_series_code").occupational_series
    topc = u[u.category.eq("T")].groupby("occupational_series_code").n.sum().sort_values(ascending=False).head(3)
    tops = [sname[c_] for c_ in topc.index]
    pk = p[p.age_group.ne("Unknown")].groupby("age_group").apply(lambda x: 100 * x.loc[x.perm, "n"].sum() / x.n.sum(), include_groups=False)
    _under25_raw_check(d, p, u, topc, pk)
    assert 22.5 <= share_tech <= 27.5, "'a quarter were technicians' no longer holds"
    assert share_entry < share_tech / 2, "'only 12% in entry-level professional jobs' vs a quarter no longer holds"
    assert pk["Under 25"] < pk["30 and over"] - 15, "'only 52% vs 73%' no longer holds"
    assert 45 <= pk["Under 25"] <= 55, "'half of them' no longer holds"
    say(f"""Under-25 federal hires, {d.POOL}: technicians {pct(share_tech)} ({pct(share_tech, 1)}; biggest series:
{", ".join(s.title() for s in tops)}); entry-level professional jobs {pct(share_entry)} ({pct(share_entry, 1)}).
Permanent appointment: {pct(pk['Under 25'])} of under-25s ({pct(pk['Under 25'], 1)}),
against {pct(pk['30 and over'])} of hires 30 and older ({pct(pk['30 and over'], 1)}).""")


def management_analysts(d):
    """Post: this year the government hired N management and program analysts at the entry grades. Returns (all ages, under 25)."""
    g, con, E, EN, Y1, WM = d.g, d.con, d.E, d.EN, d.Y1, d.WM
    MA = E["analyst_series"]
    an = lambda x: x[x.cy.eq(Y1) & x.mo.le(WM) & x.occupational_series_code.isin(MA) & x.pay_plan_code.isin(EN["pay_plans"]) & x.gr.isin(EN["grades"])]
    mx = an(g); ma_all, ma_u25 = mx.n.sum(), mx.loc[mx.u25, "n"].sum()
    # Second check, from the raw files.
    r7 = con.execute(f"""SELECT sum(cnt), sum(cnt) FILTER (WHERE {d.u25_sql}) FROM raw WHERE cy = {Y1} AND mo <= {WM} AND occupational_series_code IN ({sql_in(MA)})
    AND pay_plan_code IN ({sql_in(EN['pay_plans'])}) AND try_cast(grade AS int) IN ({', '.join(map(str, EN['grades']))})""").fetchone()
    assert_matches(r7, (ma_all, ma_u25), "raw and grouped file disagree on management analysts")
    say(f"""{d.WINDOW} {Y1}: the government hired {n(ma_all)} management and program analysts (series {", ".join(MA)})
at the entry grades (GS-5/7).""")
    return ma_all, ma_u25


# ---- Hires aged 20 to 24, at GS-7 or below ---------------------------------------------------------------------
def _grade_table(d, a):
    """Counts of 20-24 hires by period: on GS grades, at or below the top entry grade, and on other pay plans."""
    GSL, TOP, GY = d.GSL, d.TOP, d.GY
    a["gs"] = a.pay_plan_code.isin(GSL) & a.gr.between(1, 15)
    PERIODS = {f"{GY}": a.cy.eq(GY), f"{d.WINDOW} {d.Y1}": a.cy.eq(d.Y1) & a.mo.le(d.WM)}
    rows = []
    for per, m in PERIODS.items():
        x = a[m]; gs = x[x.gs]
        rows.append({"period": per, "on GS grades": gs.n.sum(),
                     f"GS-{TOP} or below": gs.loc[gs.gr.le(TOP), "n"].sum(), "other pay plans (left out)": x.loc[~x.gs, "n"].sum()})
    gt = pd.DataFrame(rows)
    for c_ in [f"GS-{TOP} or below"]:
        gt[c_ + " (%)"] = 100 * gt[c_] / gt["on GS grades"]
    gt["other pay plans (%)"] = 100 * gt["other pay plans (left out)"] / (gt["on GS grades"] + gt["other pay plans (left out)"])
    return gt


def _grade_table_raw_check(d, gt):
    """Second check: the raw accession files, read directly (not through the grouped file)."""
    con, GSL, TOP, GY, Y1, WM = d.con, d.GSL, d.TOP, d.GY, d.Y1, d.WM
    rr = con.execute(f"""SELECT cy, mo, try_cast(grade AS int) AS gr, sum(cnt) AS n FROM raw
    WHERE upper(trim(age_bracket)) = '20-24' AND pay_plan_code IN ({sql_in(GSL)}) AND try_cast(grade AS int) BETWEEN 1 AND 15
    AND cy IN ({GY}, {Y1}) GROUP BY ALL""").df()
    ro = con.execute(f"""SELECT cy, mo, sum(cnt) AS n FROM raw WHERE upper(trim(age_bracket)) = '20-24' AND cy IN ({GY}, {Y1})
    AND (pay_plan_code IN ({sql_in(GSL)}) AND try_cast(grade AS int) BETWEEN 1 AND 15) IS NOT TRUE GROUP BY ALL""").df()
    for per, sel in ((f"{GY}", rr.cy.eq(GY)), (f"{d.WINDOW} {Y1}", rr.cy.eq(Y1) & rr.mo.le(WM))):
        r_ = rr[sel]; t_ = gt[gt.period == per].iloc[0]
        o_ = ro[ro.cy.eq(GY)] if per == f"{GY}" else ro[ro.cy.eq(Y1) & ro.mo.le(WM)]
        assert r_.n.sum() == t_["on GS grades"] and r_.loc[r_.gr.le(TOP), "n"].sum() == t_[f"GS-{TOP} or below"] and o_.n.sum() == t_["other pay plans (left out)"], f"raw and grouped file disagree: {per}"


def started_at_gs7_or_below(d):
    """Post: 88% of new hires aged 20 to 24 started at GS-7 or below (calendar year of the chart, and this year's window)."""
    g, cfg, E, TOP, GSL = d.g, d.cfg, d.E, d.TOP, d.GSL
    assert E["grade_chart"]["age_brackets"] == ["20-24"] and TOP == cfg["charts"]["post_figures"]["grade_chart"]["through_grade"]
    a = g[g.age_bracket.str.strip().str.upper().eq("20-24")].copy()
    gt = _grade_table(d, a)
    _grade_table_raw_check(d, gt)
    assert round(gt.iloc[0][f"GS-{TOP} or below (%)"]) == 88, "'88% started at GS-7 or below' no longer holds"
    rows_md = "\n".join(f"| {r.period} | {n(r['on GS grades'])} | {n(r[f'GS-{TOP} or below'])} ({pct(r[f'GS-{TOP} or below (%)'], 1)}) "
                        f"| {n(r['other pay plans (left out)'])} ({pct(r['other pay plans (%)'], 1)}) |" for _, r in gt.iterrows())
    say(f"""New hires aged 20 to 24 on the General Schedule and equivalent pay plans ({", ".join(GSL)}), by starting grade:

| Period | Hired on GS grades | Started at GS-{TOP} or below | On other pay plans (left out; share of the age group) |
|---|---|---|---|
{rows_md}

Raw-file check matches every count exactly.""")


def schedule_d_share_of_young_low_grade(d):
    """Of those young, low-grade hires, how many were trainees (Schedule D)? One table: chart year and pooled years."""
    g, con, P0, P1, GY, GSL, TOP, SD, gb, PERM = d.g, d.con, d.P0, d.P1, d.GY, d.GSL, d.TOP, d.SD, d.gb, d.PERM
    rows = []
    for label, (y0_, y1_) in {str(GY): (GY, GY), d.POOL: (P0, P1)}.items():
        x = g[g.cy.between(y0_, y1_) & g.age_bracket.eq(gb) & g.pay_plan_code.isin(GSL) & g.gr.between(1, TOP)]
        sd = x.appointment_type_code.isin(SD); perm_other = ~sd & x.perm
        r = con.execute(f"""SELECT sum(cnt), sum(cnt) FILTER (WHERE appointment_type_code IN ({sql_in(SD)})),
        sum(cnt) FILTER (WHERE appointment_type_code NOT IN ({sql_in(SD)}) AND appointment_type_code IN ({sql_in(PERM)}))
        FROM raw WHERE cy BETWEEN {y0_} AND {y1_} AND upper(trim(age_bracket)) = '{gb}' AND pay_plan_code IN ({sql_in(GSL)})
        AND try_cast(grade AS int) BETWEEN 1 AND {TOP}""").fetchone()
        assert_matches((x.n.sum(), x.loc[sd, "n"].sum(), x.loc[perm_other, "n"].sum()), r, "raw and grouped files disagree")
        assert x.loc[sd, "n"].sum() < x.n.sum() / 4, "Schedule D is no longer a small part of these hires"
        rows.append(f"| {label} | {n(r[0])} | {n(r[1])} ({pct(100 * r[1] / r[0])}) | {n(r[2])} | {n(r[0] - r[1] - r[2])} |")
    say(f"New hires aged {gb} starting at GS-{TOP} or below (years pooled are totals, not averages)\n\n| Years | All | Schedule D | Other, permanent | Other, not permanent |\n|---|--:|--:|--:|--:|\n" + "\n".join(rows))


def pathways_share_of_young_low_grade(d):
    """Post: "most of those young, low-grade hires didn't come in through Pathways: in 2024, only 14% did." A full calendar year."""
    g, GY, GSL, TOP, SD, gb = d.g, d.GY, d.GSL, d.TOP, d.SD, d.gb
    x = g[g.cy.eq(GY) & g.age_bracket.eq(gb) & g.pay_plan_code.isin(GSL) & g.gr.between(1, TOP)]
    share_sd = 100 * x.loc[x.appointment_type_code.isin(SD), "n"].sum() / x.n.sum()
    assert GY == 2024 and round(share_sd) == 14, "the Pathways share the post quotes has changed"
    say(f"In {GY}, {pct(share_sd)} of {n(x.n.sum())} new hires aged {gb} starting at GS-{TOP} or below were on Schedule D (counts re-checked against the raw files above).")


# ---- When it does, the jobs mostly go to older candidates -------------------------------------------------------
def under25_entry_hires(d, p, ent_all, ma_all, ma_u25):
    """Post: of ~16,400 entry-level white-collar hires a year, only about 4,800 went to people under 25. Returns the yearly under-25 count."""
    con, P0, P1, NY = d.con, d.P0, d.P1, d.NY
    u25_ent = p.loc[p.entry & p.u25, "n"].sum() / NY
    assert u25_ent < ent_all / 3, "'only about 4,800 of 16,400' no longer holds"
    assert con.execute(f"SELECT sum(cnt) FROM raw WHERE cy BETWEEN {P0} AND {P1} AND {d.u25_sql} AND {d.entry_sql}").fetchone()[0] / NY == u25_ent, "raw and grouped file disagree"
    say(f"""Of those {about(ent_all)} entry-level white-collar hires a year, about {about(u25_ent)}
({n(u25_ent)}) went to people under 25. Of {d.Y1}'s {n(ma_all)} entry-level management and program analysts,
{n(ma_u25)} were under 25.""")
    return u25_ent


def under25_entry_hires_contractor_section(d, p, u25_ent):
    """Post, contractor section: "the 4,800 or so under-25s the government itself hires into entry-level white-collar jobs each year."."""
    assert about(u25_ent) == "4,800", "the under-25 entry-level figure has moved"
    u25_all = p.loc[p.u25, "n"].sum() / d.NY
    say(f"Under-25 hires a year, {d.POOL}: {n(u25_ent)} into entry-level professional and administrative jobs, {n(u25_all)} into all jobs. The post's 4,800 is the first.")


def _gs9_counts(d):
    """Entry-level counts with GS-5 through GS-9 counted as entry-level, against GS-5/7, with their raw-file recount."""
    g, con, E, EN, P0, P1, NY = d.g, d.con, d.E, d.EN, d.P0, d.P1, d.NY
    X9 = E["entry_through_gs9"]; OVR9 = {**d.OVR, **{str(k): v for k, v in X9["extra_category_override"].items()}}
    cat9 = g.occupational_series_code.map(OVR9).fillna(g.category)
    g["entry9"] = cat9.isin(EN["categories"]) & g.pay_plan_code.isin(EN["pay_plans"]) & g.gr.isin(X9["grades"])
    p9 = g[g.cy.between(P0, P1)]
    known = lambda x: x.loc[x.age_group.ne("Unknown"), "n"].sum()
    e9 = p9[p9.entry9]; e7 = p9[p9.entry]
    avg9 = e9.n.sum() / NY
    u25_9, u25_7, u25_all = (100 * x.loc[x.u25, "n"].sum() / known(x) for x in (e9, e7, p9))
    # Second check: the raw accession files, with the same category rule in SQL.
    e9_sql = f"""({nfd.cat_sql(OVR9)}) IN ({sql_in(EN["categories"])}) AND pay_plan_code IN ({sql_in(EN["pay_plans"])}) AND try_cast(grade AS int) IN ({", ".join(map(str, X9["grades"]))})"""
    rw = con.execute(f"""SELECT sum(cnt) AS n, sum(cnt) FILTER (WHERE {d.u25_sql}) AS u25
    FROM raw WHERE cy BETWEEN {P0} AND {P1} AND {e9_sql}""").fetchone()
    assert_matches(rw, (e9.n.sum(), e9.loc[e9.u25, "n"].sum()), "raw and grouped file disagree on the GS-5 to 9 count")
    rk = con.execute(f"""SELECT sum(cnt) FILTER (WHERE {d.entry_sql}) AS e7, sum(cnt) AS tot,
    sum(cnt) FILTER (WHERE {d.entry_sql} AND {d.age_case} IS NOT NULL) AS e7_known,
    sum(cnt) FILTER (WHERE {d.u25_sql} AND {d.entry_sql}) AS e7_u25, sum(cnt) FILTER (WHERE {d.u25_sql}) AS all_u25, sum(cnt) FILTER (WHERE {d.age_case} IS NOT NULL) AS all_known,
    sum(cnt) FILTER (WHERE {e9_sql} AND {d.age_case} IS NOT NULL) AS e9_known
    FROM raw WHERE cy BETWEEN {P0} AND {P1}""").fetchone()
    assert rk[0] == e7.n.sum() and rk[1] == p9.n.sum() and rk[3] == e7.loc[e7.u25, "n"].sum() and rk[4] == p9.loc[p9.u25, "n"].sum(), "raw and grouped file disagree on GS-5/7 or all hires"
    assert rk[2] == known(e7) and rk[5] == known(p9) and rk[6] == known(e9), "raw and grouped file disagree on hires with a recorded age"
    assert round(avg9, -2) == 33500, "'about 33,500 a year' no longer holds"
    assert round(u25_9) == 19 and round(u25_7) == 29 and round(u25_all) == 16, "'19%, against 29% at GS-5 and GS-7 and 16% overall' no longer holds"
    return p9, e9, e7, avg9, u25_9, u25_7, u25_all


def _young_above_gs7(d, p9):
    """Why GS-9 is a reasonable cutoff: young hires above GS-7, all jobs vs professional and administrative jobs (GS-type pay plans, grades 1-15)."""
    con, E, EN, P0, P1 = d.con, d.E, d.EN, d.P0, d.P1
    y = p9[p9.age_bracket.str.strip().str.upper().eq("20-24") & p9.pay_plan_code.isin(E["gs_like_pay_plans"])].copy()
    y = y[y.gr.between(1, 15)]
    y["pa"] = y.category.isin(EN["categories"])
    above_all = 100 * y.loc[y.gr > 7, "n"].sum() / y.n.sum()
    above_pa = 100 * y.loc[y.pa & (y.gr > 7), "n"].sum() / y.loc[y.pa, "n"].sum()
    ry = con.execute(f"""SELECT ({nfd.cat_sql(d.OVR)}) IN ({sql_in(EN["categories"])}) AS pa, try_cast(grade AS int) > 7 AS above, sum(cnt) AS n
    FROM raw WHERE cy BETWEEN {P0} AND {P1} AND upper(trim(age_bracket)) = '20-24' AND pay_plan_code IN ({sql_in(E["gs_like_pay_plans"])})
    AND try_cast(grade AS int) BETWEEN 1 AND 15 GROUP BY ALL""").df()
    assert ry.n.sum() == y.n.sum() and ry.loc[ry.above, "n"].sum() == y.loc[y.gr > 7, "n"].sum(), "raw and grouped file disagree on young hires above GS-7"
    assert ry.loc[ry.pa, "n"].sum() == y.loc[y.pa, "n"].sum() and ry.loc[ry.pa & ry.above, "n"].sum() == y.loc[y.pa & (y.gr > 7), "n"].sum(), "raw and grouped file disagree on professional/administrative"
    assert 9 <= above_all <= 11 and 29 <= above_pa < 33.3, "'about one in ten, but nearly one in three in professional jobs' no longer holds"
    return y, above_all, above_pa


def footnote_entry_through_gs9(d):
    """Footnote: counting GS-5 through GS-9 as entry-level gives about 33,500 hires a year; 19% under 25, against 29% at GS-5/7 and 16% overall."""
    p9, e9, e7, avg9, u25_9, u25_7, u25_all = _gs9_counts(d)
    y, above_all, above_pa = _young_above_gs7(d, p9)
    say(f"""Footnote, {d.POOL}: counting GS-5 through GS-9 as entry-level gives {n(avg9)} hires a year ({pct(100 * e9.n.sum() / p9.n.sum(), 1)} of new hires),
against {n(e7.n.sum() / d.NY)} at GS-5 and GS-7. Under 25 (share of hires with a recorded age): {pct(u25_9, 1)} at GS-5 to 9,
{pct(u25_7, 1)} at GS-5 and GS-7, {pct(u25_all, 1)} of all new hires. Raw-file check matches.
Hires aged 20 to 24 on GS-type grades who started above GS-7: {pct(above_all, 1)} of {n(y.n.sum())}; in professional and administrative jobs,
{pct(above_pa, 1)} of {n(y.loc[y.pa, "n"].sum())}.""")


# ---- Entry-level postings on USAJobs ----------------------------------------------------------------------------
def _entry_postings_by_year(d):
    """Entry-level postings by year, and how many were restricted (open to no new grad), from data/entry_grade_postings.parquet."""
    g, EN, PO = d.g, d.EN, d.PO
    public_paths, pw_paths = [PO["public_path"]], PO["pathways_paths"]
    # Each series' category is the one most of its new hires since the first posting year carry (with the overrides), as in figures.ipynb.
    scat = g[g.cy >= min(PO["years"])].groupby(["occupational_series_code", "category"]).n.sum().reset_index().sort_values("n") \
        .drop_duplicates("occupational_series_code", keep="last").set_index("occupational_series_code").category
    ep = pd.read_parquet(ROOT / "data/entry_grade_postings.parquet")
    ep = ep[ep.series.map(scat).isin(EN["categories"])].copy()
    ep["paths_l"] = split_paths(ep.paths)
    ep["restricted"] = ep.paths_l.map(lambda ps: len(ps) > 0 and not any(x in public_paths + pw_paths for x in ps))
    byy = ep.groupby("year").agg(postings=("control_number", "count"), restricted=("restricted", "sum"))
    byy["restricted (%)"] = 100 * byy.restricted / byy.postings
    return byy


def _entry_postings_by_year_check(d):
    """Second check: re-read the pinned month files from HuggingFace and count with SQL and JSON functions (not get_data.py's pandas path)."""
    con, EN, PO, OVR = d.con, d.EN, d.PO, d.OVR
    hp_years, WLM = PO["years"], PO["window_last_month"]
    public_paths, pw_paths = [PO["public_path"]], PO["pathways_paths"]
    con.execute("INSTALL httpfs; LOAD httpfs;")
    urls = [hf_url(d, yy, mm) for yy in hp_years for mm in range(1, WLM + 1)]
    retry(lambda: con.execute(f"""CREATE OR REPLACE TEMP TABLE posts AS SELECT * FROM (
    SELECT usajobsControlNumber AS cn, positionOpenDate AS od, payScale AS pp, try_cast(minimumGrade AS int) AS lg,
           json_extract_string(jobCategories, '$[0].series') AS series, coalesce(json_extract_string(hiringPaths, '$[*].hiringPath'), []) AS paths, filename AS f
    FROM read_parquet({urls!r}, filename = true)) WHERE cast(substr(od, 1, 4) AS int) IN ({", ".join(map(str, hp_years))}) AND cast(substr(od, 6, 2) AS int) <= {WLM}"""))
    con.execute("CREATE OR REPLACE TEMP TABLE posts1 AS SELECT * EXCLUDE rn FROM (SELECT *, row_number() OVER (PARTITION BY cn ORDER BY f DESC) AS rn FROM posts) WHERE rn = 1")
    con.execute(f"""CREATE OR REPLACE TEMP TABLE sercat AS SELECT occupational_series_code AS series, arg_max(c, n) AS cat FROM (
    SELECT occupational_series_code, ({nfd.cat_sql(OVR)}) AS c, sum(cnt) AS n FROM raw WHERE cy >= {min(hp_years)} GROUP BY ALL) GROUP BY 1""")
    return con.execute(f"""SELECT cast(substr(od, 1, 4) AS int) AS year, count(*) AS postings,
    count(*) FILTER (WHERE len(paths) > 0 AND NOT list_has_any(paths, {public_paths + pw_paths!r})) AS restricted
    FROM posts1 JOIN sercat USING (series) WHERE pp IN ({sql_in(EN["pay_plans"])}) AND lg IN ({", ".join(map(str, EN["grades"]))}) AND cat IN ({sql_in(EN["categories"])})
    GROUP BY 1 ORDER BY 1""").df().set_index("year")


def restricted_entry_postings(d):
    """Post: many entry-level postings aren't open to a new grad at all (a majority this year)."""
    Y1, WLM = d.Y1, d.PO["window_last_month"]
    byy = _entry_postings_by_year(d)
    vs = _entry_postings_by_year_check(d)
    assert list(vs.index) == list(byy.index) and (vs.postings == byy.postings).all() and (vs.restricted == byy.restricted).all(), "pinned HuggingFace files and get_data.py's postings disagree"
    assert byy.loc[Y1, "restricted (%)"] > 50, "'many aren't open to a new grad at all' (a majority) no longer holds"
    say(f"""January-{nfd.month_name(WLM)} {Y1}: of {n(byy.loc[Y1, 'postings'])} entry-level postings on USAJobs, {pct(byy.loc[Y1, 'restricted (%)'])}
({int(byy.loc[Y1, 'restricted']):,}; {pct(byy.loc[Y1, 'restricted (%)'], 1)}) were open only to current or former federal employees, veterans, military
spouses and other listed groups: not to the public, and not to students or recent graduates.""")


# ---- DOT, including the FAA -------------------------------------------------------------------------------------
def _dot_postings(d):
    """DOT postings opened in the department's year, with the flags the post counts (public, internal-only, students-only, entry)."""
    PO, EN, Y1 = d.PO, d.EN, d.Y1
    D = PO["department"]
    dot = pd.read_parquet(ROOT / "data/department_postings.parquet")
    assert dot.control_number.is_unique
    dot = dot[dot.open_date.str[:4].eq(str(D["year"]))].copy()
    assert D["year"] == Y1
    dot["paths_l"] = split_paths(dot.paths)
    f = pd.DataFrame(index=dot.index)
    f["pub"] = dot.paths_l.map(lambda ps: PO["public_path"] in ps)
    f["internal_only"] = dot.paths_l.map(lambda ps: ps == [PO["internal_path"]])
    f["students_only"] = dot.paths_l.map(lambda ps: len(ps) > 0 and set(ps) <= set(PO["pathways_paths"]))
    low = dot.low_grade.str.lstrip("0")
    f["gs_entry"] = f.pub & dot.pay_plan.isin(["GS", "FG"]) & low.isin([str(x) for x in EN["grades"]])
    f["fv_f"] = f.pub & dot.pay_plan.eq("FV") & dot.low_grade.eq("F")
    f["entry"] = f.gs_entry | f.fv_f
    # The figure's definition (config's entry grades by pay plan) must give the same count as GS/FG 5 and 7 plus FV band F.
    fig_entry = f.pub & pd.Series([str(gg) in D["entry_grades"].get(pp_, []) for pp_, gg in zip(dot.pay_plan, dot.low_grade)], index=dot.index)
    assert fig_entry.sum() == f.entry.sum(), "figures.ipynb's entry-grade rule and this notebook's disagree"
    return dot, f


def _dot_raw_check(d, dot, f):
    """Second check: the pinned month files again, with SQL and JSON functions."""
    con, PO, EN = d.con, d.PO, d.EN
    D = PO["department"]; pw_paths = PO["pathways_paths"]
    months = list(range(1, D["last_month"] + 1))
    dv = retry(lambda: con.execute(f"""SELECT count(*) AS n, count(DISTINCT usajobsControlNumber) AS u, max(positionOpenDate) AS latest,
    count(*) FILTER (WHERE list_contains(ps, '{PO["public_path"]}')) AS pub,
    count(*) FILTER (WHERE ps = ['{PO["internal_path"]}']) AS internal,
    count(*) FILTER (WHERE len(ps) > 0 AND list_has_all({pw_paths!r}, ps)) AS students,
    count(*) FILTER (WHERE list_contains(ps, '{PO["public_path"]}') AND payScale IN ('GS', 'FG') AND try_cast(minimumGrade AS int) IN ({", ".join(map(str, EN["grades"]))})) AS gs_entry,
    count(*) FILTER (WHERE list_contains(ps, '{PO["public_path"]}') AND payScale = 'FV' AND minimumGrade = 'F') AS fv_f
    FROM (SELECT *, coalesce(json_extract_string(hiringPaths, '$[*].hiringPath'), []) AS ps
          FROM read_parquet({[hf_url(d, D["year"], mm) for mm in months]!r}) WHERE hiringDepartmentName = '{D["name"]}' AND positionOpenDate LIKE '{D["year"]}%')""").fetchone())
    assert dv[0] == dv[1] == len(dot), "pinned HuggingFace files and get_data.py's department file disagree on the count (or a posting repeats)"
    assert dv[2] == dot.open_date.max()
    assert tuple(dv[3:]) == (f.pub.sum(), f.internal_only.sum(), f.students_only.sum(), f.gs_entry.sum(), f.fv_f.sum()), "pinned HuggingFace files and get_data.py's department file disagree"
    return months


def dot_postings(d):
    """Post: DOT posted N jobs in 2026, only 821 open to the public; 27 start at GS-5/7 and 10 more at FAA band F; only 14 internships."""
    D = d.PO["department"]
    dot, f = _dot_postings(d)
    months = _dot_raw_check(d, dot, f)
    pub, internal_only, students_only, gs_entry, fv_f, entry = f.pub, f.internal_only, f.students_only, f.gs_entry, f.fv_f, f.entry
    assert pub.sum() < 0.2 * len(dot) and internal_only.sum() > 0.7 * len(dot), "'only 821 open to the public' no longer holds"
    assert gs_entry.sum() == 27 and fv_f.sum() == 10, "'27 start at GS-5 or GS-7, and 10 more at band F' no longer holds"
    assert students_only.sum() < 0.01 * len(dot), "'only 14 internships' no longer small"
    say(f"""DOT postings opened in {D["year"]} (month files {", ".join(f"{D['year']}_{mm:02d}" for mm in months)}; latest open date {dot.open_date.max()}):
{n(len(dot))} postings. Open to the public: {n(pub.sum())}. Open only to people inside the agency: {n(internal_only.sum())}.
Of the {n(pub.sum())}, {n(gs_entry.sum())} start at GS-5 or GS-7, and {n(fv_f.sum())} more at the FAA's band F.
Internships limited to students or recent graduates: {n(students_only.sum())} of {n(len(dot))}.""")
    dot["paths"] = dot.paths_l
    with pd.option_context("display.width", 250, "display.max_colwidth", 70, "display.max_rows", 100):
        display(dot[entry | students_only][["control_number", "agency", "title", "pay_plan", "low_grade", "paths"]].sort_values(["pay_plan", "low_grade"]))


# ---- The new-grad programs are mostly gone ----------------------------------------------------------------------
PATHWAYS_LABELS = {"INTERN": "Pathways interns", "RECENT GRAD": "Recent graduates", "STUDENT TRAINEE": "Student trainees", "PMF": "Presidential Management Fellows (PMF)"}


def pathways_hires(d):
    """Post: Pathways hires this year are about a third of what they were in 2024 (same months). Returns the year-by-group table."""
    con, E, Y0, Y1, WM, POL = d.con, d.E, d.Y0, d.Y1, d.WM, d.POL
    CMP = E["compare_years"]
    pwh = pd.read_parquet(ROOT / "data/pathways_hires.parquet")
    pwh["yr"] = pwh.eff.str[:4].astype(int); pwh["mm"] = pwh.eff.str[4:].astype(int); pwh["k"] = pwh.pathways_group.str.upper()
    pw = pwh[pwh.mm.le(WM) & pwh.yr.isin(CMP)].pivot_table(index="yr", columns="k", values="n", aggfunc="sum", fill_value=0)
    YRS = CMP
    # Second check, from the raw files.
    rp = con.execute(f"""SELECT cy, upper(pathways_group) AS k, sum(cnt) AS n FROM raw WHERE mo <= {WM} AND cy IN ({", ".join(map(str, YRS))})
    AND pathways_group IS NOT NULL AND pathways_group <> '' GROUP BY ALL""").df().pivot(index="cy", columns="k", values="n").fillna(0)
    LBL = PATHWAYS_LABELS
    assert set(LBL) == set(E["pathways_labels"]) and set(pw.columns) == set(LBL) == set(rp.columns), "Pathways groups differ from the four in config"
    for k in LBL:
        assert (rp.reindex(YRS)[k].fillna(0).values == pw.loc[YRS, k].values).all(), f"raw and grouped file disagree on {k}"
    tot = pw.loc[YRS, list(LBL)].sum(axis=1)
    assert pw.loc[Y1, "PMF"] == 0
    assert 0.28 <= tot[Y1] / tot[Y0] <= 0.38, "'about a third of what they did in 2024' no longer holds"
    rows = "\n".join(f"| {LBL[k]} | " + " | ".join(n(pw.loc[y, k]) for y in YRS) + " |" for k in LBL)
    say(f"""Pathways hires, {d.WINDOW}:

| | {" | ".join(map(str, YRS))} |
|---|---|---|---|
{rows}
| Total | {" | ".join(n(tot[y]) for y in YRS)} |

{Y1} total is {pct(100 * tot[Y1] / tot[Y0])} of {Y0}'s. PMF ended by {POL['pmf_ended_by']}.""")
    return pw


# ---- Pathways groups by year: government-wide, NRCS, FAA, DOT --------------------------------------------------
def trainee_hires(d):
    """data/trainee_hires.parquet, January through the window month."""
    th = pd.read_parquet(ROOT / "data/trainee_hires.parquet")
    th["yr"] = th.eff.str[:4].astype(int); th = th[th.eff.str[4:].astype(int) <= d.WM]
    return th


def _pathways_group_table(d, th, name, mask, where, YEARS, LBL4):
    """Hires by year and Pathways group for one slice (government-wide, NRCS, FAA or DOT), checked against the raw files."""
    con, TR, WM, SD = d.con, d.E["trainee"], d.WM, d.SD
    x = th[mask(th)]
    t = x[x.pathways_group.ne("")].pivot_table(index="yr", columns="pathways_group", values="n", aggfunc="sum").reindex(index=YEARS, columns=list(LBL4)).fillna(0).astype(int)
    # Second check: the raw accession files.
    r = con.execute(f"""SELECT cy, upper(trim(pathways_group)) AS k, sum(cnt) AS n FROM raw WHERE mo <= {WM} AND cy >= {TR['first_year']}
    AND coalesce(pathways_group, '') <> '' AND {where} GROUP BY ALL""").df().pivot(index="cy", columns="k", values="n").reindex(index=YEARS, columns=list(LBL4)).fillna(0).astype(int)
    assert (t.values == r.values).all(), f"{name}: raw and grouped files disagree"
    t.columns = [LBL4[k] for k in t.columns]
    t.insert(3, "Those three", t.iloc[:, :3].sum(axis=1)); t["All four"] = t["Those three"] + t["Student trainees"]
    t["On Schedule D"] = x[x.appointment_type_code.isin(SD)].groupby("yr").n.sum().reindex(YEARS, fill_value=0)
    t["All new hires"] = x.groupby("yr").n.sum().reindex(YEARS, fill_value=0)
    return t


def pathways_groups_by_year(d, th):
    """Pathways groups by year, same months each year: government-wide, NRCS, FAA, DOT. Prints the four tables; returns them by name."""
    TR = d.E["trainee"]; STG = TR["student_trainee_group"]
    LBL4 = {"INTERN": "Interns", "RECENT GRAD": "Recent graduates", "PMF": "PMF", STG: "Student trainees"}
    YEARS = list(range(TR["first_year"], d.Y1 + 1))
    WHERE = {"Government-wide": (lambda x: x.yr > 0, "TRUE"),
             "NRCS": (lambda x: x.agency_subelement_code.eq(TR["nrcs_subelement_code"]), f"agency_subelement_code = '{TR['nrcs_subelement_code']}'"),
             "FAA": (lambda x: x.agency_subelement_code.eq(TR["faa_subelement_code"]), f"agency_subelement_code = '{TR['faa_subelement_code']}'"),
             "DOT": (lambda x: x.agency_code.eq(TR["dot_agency_code"]), f"agency_code = '{TR['dot_agency_code']}'")}
    T = {name: _pathways_group_table(d, th, name, mask, where, YEARS, LBL4) for name, (mask, where) in WHERE.items()}
    for name, t in T.items():
        say(f"**{name}**, {d.WINDOW}\n\n| Year | " + " | ".join(t.columns) + " |\n|---|" + "--:|" * len(t.columns) + "\n"
            + "\n".join(f"| {y} | " + " | ".join(n(v) for v in row) + " |" for y, row in zip(t.index, t.values)))
    return T


def student_trainees_not_schedule_d(d, th, T):
    """Student trainees are in OPM's pathways_group field but almost none are on Schedule D; 'about a third' holds with or without them."""
    con, TR, Y0, Y1, WM, SD = d.con, d.E["trainee"], d.Y0, d.Y1, d.WM, d.SD
    STG = TR["student_trainee_group"]
    st_ = th[th.pathways_group.eq(STG)]
    st_cmp = st_[st_.yr.eq(Y0)]
    st_d = st_cmp.loc[st_cmp.appointment_type_code.isin(SD), "n"].sum()
    st_d_raw = con.execute(f"""SELECT coalesce(sum(cnt), 0) FROM raw WHERE cy = {Y0} AND mo <= {WM} AND upper(trim(pathways_group)) = '{STG}'
    AND appointment_type_code IN ({sql_in(SD)})""").fetchone()[0]
    assert st_d == st_d_raw
    assert st_.loc[st_.appointment_type_code.isin(SD), "n"].sum() < 0.01 * st_.n.sum(), "student trainees are now often on Schedule D"
    G_ = T["Government-wide"]
    r4, r3 = G_.loc[Y1, "All four"] / G_.loc[Y0, "All four"], G_.loc[Y1, "Those three"] / G_.loc[Y0, "Those three"]
    assert 0.28 <= r3 <= 0.38 and 0.28 <= r4 <= 0.38, "'about a third' depends on whether student trainees are counted"
    say(f"""**Student trainees are not Schedule D hires.** {d.WINDOW} {Y0}: {n(st_d)} of {n(st_cmp.n.sum())} were on Schedule D (raw files: {n(st_d_raw)}).
{Y1} as a share of {Y0}: {pct(100 * r4)} with them, {pct(100 * r3)} without them.""")


def pathways_fy2014_scale(d):
    """Outside figure for scale (not the same measure): OPM's study counts fiscal 2014 appointments, which may include conversions and repeats."""
    F = d.F
    ours = d.con.execute("""SELECT sum(cnt) FROM raw WHERE personnel_action_effective_date_yyyymm BETWEEN '201310' AND '201409'
    AND upper(trim(pathways_group)) IN ('INTERN', 'RECENT GRAD', 'PMF')""").fetchone()[0]
    say(f"""Fiscal 2014, interns, recent graduates and PMF: {n(ours)} new hires here; {n(F['pathways_appointments_fy2014'])} appointments in {F['opm_study']}. The gap is not reconciled.""")


def pathways_table_wording(d, T):
    """The post's wording about the tables above (each table was checked against the raw files): 14,100 to 8,000; NRCS 260 to 360, none this year; FAA 288, 4, 79."""
    Y1 = d.Y1
    G_, NR, FA_ = T["Government-wide"], T["NRCS"], T["FAA"]
    # "never huge, and by 2024 they were well below where they'd been: about 14,100 in January-October 2015 and 8,000 in ... 2024"
    assert d.WINDOW == "January-October" and about(G_.loc[2015, "Those three"]) == "14,100" and about(G_.loc[2024, "Those three"]) == "8,000"
    assert G_.loc[2024, "Those three"] < 0.7 * G_.loc[2015, "Those three"], "'well below' no longer holds"
    # NRCS "about 260 to 360 Pathways interns, recent graduates and PMFs in the first nine months of each year from 2022 to 2024 ... this year none"
    nr = NR.loc[2022:2024, "Those three"]
    assert about(nr.min(), 10) == "260" and about(nr.max(), 10) == "360" and NR.loc[Y1, "Those three"] == 0
    # FAA "hired 288 of them [student trainees] in January-September 2024, four in the same months of 2025 and 79 this year"
    assert (FA_.loc[2024, "Student trainees"], FA_.loc[2025, "Student trainees"], FA_.loc[Y1, "Student trainees"]) == (288, 4, 79)
    say(f"""Pathways and PMF, {d.WINDOW}: {n(G_.loc[2015, 'Those three'])} in 2015, {n(G_.loc[2024, 'Those three'])} in 2024.
NRCS, same three, 2022-2024: {", ".join(n(v) for v in nr)}; {Y1}: {n(NR.loc[Y1, 'Those three'])} (student trainees: {n(NR.loc[Y1, 'Student trainees'])}).
FAA student trainees: {n(FA_.loc[2024, 'Student trainees'])} (2024), {n(FA_.loc[2025, 'Student trainees'])} (2025), {n(FA_.loc[Y1, 'Student trainees'])} ({Y1}).""")


def pmf_finalists(d):
    """PMF class of 2024: finalists and schools quoted in config, checked against the archived finalist list."""
    cfg, POL = d.cfg, d.POL
    M = POL["pmf"]
    # Check the figures quoted from the archived finalist list against the list itself (data/pmf_finalist_institutions.csv, from get_data.py).
    fin = pd.read_csv(ROOT / "data/pmf_finalist_institutions.csv")
    inst = fin.institution.str.upper().str.strip()
    merged = inst.map(lambda s: next((q for q in cfg["pmf"]["merge_prefixes"] if s.startswith(q)), s)).value_counts()
    by_school = {k: int(merged[k.upper()]) for k in M["finalists_by_school_2024"]}
    assert by_school == M["finalists_by_school_2024"], "finalists by school in config differ from the archived list"
    assert inst.nunique() == M["institutions_2024"] and fin.class_year.astype(str).eq(cfg["pmf"]["class_year"]).all(), "'264 schools' in config differs from the archived list"
    assert len(fin) == 822 and 0 < M["class_2024_finalists"] - len(fin) < 5, "the archived list no longer has 822 of 825 finalists"
    say(f"""PMF class of 2024: {n(M['class_2024_finalists'])} finalists from {M['class_2024_applicants']} applicants ({M['opm_release']}).
Finalists by school: {", ".join(f"{k} {v}" for k, v in M['finalists_by_school_2024'].items())}; {M['institutions_2024']} schools on the list
({M['finalist_list']}). About half got jobs: {M['placement']}.

Check against the archived list: {n(len(fin))} finalists listed; {n(inst.nunique())} institution names as the page writes them ({n(merged.size)} once sub-schools of
{", ".join(q.title() for q in cfg["pmf"]["merge_prefixes"])} are merged); finalists by school, merged: {", ".join(f"{k} {v}" for k, v in by_school.items())}.""")


# ---- Tech Force is the exception to the rule --------------------------------------------------------------------
def tech_force_gs14(d):
    """Post: under-25 hires at GS-14 were never more than six a year before this year, then jumped (mostly IT management)."""
    g, con, E, POL, Y1, WM = d.g, d.con, d.E, d.POL, d.Y1, d.WM
    HG = E["high_grade"]
    yrs_ = list(range(HG["first_year"], Y1 + 1))
    x = g[g.u25 & g.mo.le(WM) & g.cy.ge(HG["first_year"]) & g.pay_plan_code.isin(E["gs_like_pay_plans"]) & g.gr.eq(HG["grade"])]
    hg = pd.DataFrame({"under25_hires": x.groupby("cy").n.sum().reindex(yrs_, fill_value=0),
                       "in_listed_series": x[x.occupational_series_code.isin(HG["series"])].groupby("cy").n.sum().reindex(yrs_, fill_value=0)})
    # Second check, from the raw files: under 25, GS-type pay plans, this grade, January through the window month.
    rg = con.execute(f"""SELECT cy, sum(cnt) AS n, sum(cnt) FILTER (WHERE occupational_series_code IN ({sql_in(HG["series"])})) AS ins FROM raw
    WHERE {d.u25_sql} AND mo <= {WM} AND cy >= {HG["first_year"]} AND pay_plan_code IN ({sql_in(E["gs_like_pay_plans"])}) AND try_cast(grade AS int) = {HG["grade"]}
    GROUP BY cy""").df().set_index("cy").reindex(yrs_).fillna(0)
    assert (rg.n.values == hg.under25_hires.values).all() and (rg.ins.values == hg.in_listed_series.values).all(), "raw and grouped file disagree on GS-14 hires"
    before = hg.loc[hg.index < Y1, "under25_hires"]
    assert before.max() <= 6, "'never more than six in a year' no longer holds"
    assert hg.loc[Y1, "under25_hires"] > 10 * before.max()
    say(f"""Under-25 hires at GS-{HG['grade']}, {d.WINDOW}: {n(before.sum())} total in {before.index.min()}–{before.index.max()}, most in one year
{n(before.max())} ({", ".join(f"{y}: {n(v)}" for y, v in before.items())}). {Y1}: {n(hg.loc[Y1, 'under25_hires'])}, of which
{n(hg.loc[Y1, 'in_listed_series'])} in IT management (series {", ".join(HG['series'])}).

GS-14 is work "{POL['gs14_definition'][0]}" that calls for "{POL['gs14_definition'][1]}" ({POL['gs14_definition_source']}).
Tech Force launched: {POL['tech_force_source']}.""")


# ---- When entry-level hiring was easy, agencies hired -----------------------------------------------------------
def fcip_fy2009_permanent_hires(d):
    """Post: Federal Career Intern Program background, and permanent new hires in fiscal 2009 (grouped file vs raw files)."""
    g, con, F, POL = d.g, d.con, d.F, d.POL
    fy09 = g.loc[g.fy.eq(2009) & g.perm, "n"].sum()
    fy09_raw = con.execute(f"""SELECT sum(cnt) FROM raw WHERE personnel_action_effective_date_yyyymm BETWEEN '200810' AND '200909'
    AND appointment_type_code IN ({sql_in(d.PERM)})""").fetchone()[0]
    assert fy09 == fy09_raw, "grouped file and raw files disagree on FY2009 permanent new hires"
    assert F["share_of_gs579_prof_admin_hires_2008_pct"] == 50
    say(f"""Federal Career Intern Program. Created: {F['created']}. Without public notice or competition: {F['no_public_notice']}.
Half of new professional and administrative hires at those grades in 2008: {F['share_source']}.
Fiscal 2009 FCIP hires: {n(F['hires_fy2009'])} ({F['hires_fy2009_source']}).
OPM's personnel data, fiscal 2009 (October 2008–September 2009), new hires on permanent appointments: {n(fy09)} (raw files: {n(fy09_raw)}).
CBP: {POL['fcip_cbp_nteu']}. Unions: {POL['fcip_unions']}.
MSPB ruling: {F['mspb_ruling']}. Ended: {F['ended']}.""")


def fcip_share_of_hires(d):
    """The career intern program's share of all new hires. Its count is the testimony's; the denominators are OPM's data (fiscal years)."""
    g, con, F = d.g, d.con, d.F
    ALLH = g.loc[g.fy.eq(2009), "n"].sum(); PERMH = g.loc[g.fy.eq(2009) & g.perm, "n"].sum()
    r = con.execute(f"""SELECT sum(cnt), sum(cnt) FILTER (WHERE appointment_type_code IN ({sql_in(d.PERM)})) FROM raw
    WHERE personnel_action_effective_date_yyyymm BETWEEN '200810' AND '200909'""").fetchone()
    assert_matches((ALLH, PERMH), r, "raw and grouped files disagree on fiscal 2009 new hires")
    sh_all, sh_perm = 100 * F["hires_fy2009"] / ALLH, 100 * F["hires_fy2009"] / PERMH
    assert sh_perm < 20, "the program's share is now close to a quarter"
    sb = lambda fy, col: g.loc[g.fy.eq(fy) & g.appointment_type_code.eq("32") & col, "n"].sum()
    for fy, count in ((2009, F["hires_fy2009"]), (2010, F["hires_fy2010"])):
        assert count <= sb(fy, g.perm), "the program's count exceeds all permanent Schedule B hires, so Schedule B is not an upper bound"
    perm08 = g.loc[g.fy.eq(2008) & g.perm, "n"].sum()
    say(f"""Fiscal 2009: {n(F['hires_fy2009'])} career intern hires were {pct(sh_all, 1)} of {n(ALLH)} new hires and {pct(sh_perm, 1)} of {n(PERMH)} permanent new hires.
Fiscal 2008: no program count here. All permanent Schedule B hires, which include it, were {pct(100 * sb(2008, g.perm) / perm08, 1)} of permanent new hires.""")


def _permanent_by_year(d):
    """Permanent new hires by calendar year: total, age unspecified, under 30, under-30 share, and the veteran share (from 2010)."""
    g, PERM = d.g, d.PERM
    pm = g[g.perm].groupby("cy").apply(lambda x: pd.Series({"permanent": x.n.sum(), "age_unspecified": x.loc[x.age_group.eq("Unknown"), "n"].sum(),
                                                             "under30": x.loc[x.u30, "n"].sum()}), include_groups=False)
    pm["under30 (%)"] = 100 * pm.under30 / (pm.permanent - pm.age_unspecified)
    # Veterans: the grouped veteran file; the second check re-counts from the raw files.
    vt = pd.read_parquet(ROOT / "data/new_hires_by_veteran.parquet")
    vt["cy"] = vt.eff.str[:4].astype(int)
    vt = vt[vt.cy.ge(2010) & vt.appointment_type_code.isin(PERM)]
    v = vt.pivot_table(index="cy", columns="veteran_indicator", values="n", aggfunc="sum", fill_value=0)
    assert set(v.columns) == {"N", "Y"}, "veteran_indicator has values other than Y/N"
    assert (v.sum(axis=1).values == pm.loc[v.index, "permanent"].values).all(), "veteran file and new-hire file disagree on permanent new hires"
    pm["veteran (%)"] = 100 * v.Y / v.sum(axis=1)
    return pm, v


def _permanent_by_year_check(d, pm, v):
    """Second check, from the raw files: permanent hires, hires with age UNSPECIFIED, under 30, and veterans, by calendar year."""
    E = d.E
    rv = d.con.execute(f"""SELECT cy, sum(cnt) AS permanent, sum(cnt) FILTER (WHERE {d.age_case} IS NULL) AS age_unspecified,
    sum(cnt) FILTER (WHERE upper(trim(age_bracket)) IN ({sql_in(E["age_groups"]["Under 25"] + E["age_groups"]["25-29"])})) AS under30,
    sum(cnt) FILTER (WHERE veteran_indicator = 'Y') AS vy, sum(cnt) FILTER (WHERE veteran_indicator = 'N') AS vn FROM raw
    WHERE appointment_type_code IN ({sql_in(d.PERM)}) GROUP BY cy ORDER BY cy""").df().set_index("cy").fillna(0)
    assert (rv[["permanent", "age_unspecified", "under30"]].reindex(pm.index).values == pm[["permanent", "age_unspecified", "under30"]].values).all(), "raw and grouped file disagree on permanent hires by age"
    assert (rv.loc[2010:, "vy"].values == v.Y.values).all() and (rv.loc[2010:, "vn"].values == v.N.values).all(), "raw and veteran file disagree"
    # Hires effective before 2010 carry the veteran flag only when reported late in a 2010-or-later file: a sliver, and the post uses 2011 on.
    assert rv.loc[:2009, ["vy", "vn"]].sum(axis=1).sum() < 0.001 * rv.loc[:2009, "permanent"].sum()


def young_and_veteran_shares(d):
    """Post: the under-30 share of permanent hires fell from 32% (2008) to 27-29% every year 2011-2023 (5,700 to 7,300 fewer young hires a year); veterans fell from over 40% to about 24%."""
    pm, v = _permanent_by_year(d)
    _permanent_by_year_check(d, pm, v)
    display(pm.round(1))

    mid = pm.loc[2011:2023]
    assert mid.age_unspecified.sum() < 0.01 * mid.permanent.sum()
    known, actual = (mid.permanent - mid.age_unspecified).mean(), mid.under30.mean()
    gap = {b: known * pm.loc[b, "under30 (%)"] / 100 - actual for b in (2008, 2009)}
    assert round(pm.loc[2008, "under30 (%)"]) == 32
    assert mid["under30 (%)"].round().between(27, 29).all(), "'between 27% and 29% every year' no longer holds (rounded)"
    assert (mid["under30 (%)"] <= 29).all() and (mid["under30 (%)"] < pm.loc[2008, "under30 (%)"]).all(), "'stayed down through 2023' no longer holds"
    assert round(gap[2008], -2) == 7300 and round(gap[2009], -2) == 5700, "'roughly 5,700 to 7,300 fewer' no longer holds"
    vet_peak = pm.loc[2011:2014, "veteran (%)"]
    vet_start = 100 * v.loc[2011:2014, "Y"].sum() / v.loc[2011:2014].values.sum()
    vet_end = 100 * v.loc[2022:2023, "Y"].sum() / v.loc[2022:2023].values.sum()
    assert vet_start > 40 and round(vet_end) == 24, "'fell from over 40% to about 24%' no longer holds"
    say(f"""Permanent new hires under 30: {pct(pm.loc[2008, 'under30 (%)'])} in 2008 ({pct(pm.loc[2008, 'under30 (%)'], 1)}); in 2011–2023,
between {pct(mid['under30 (%)'].min(), 1)} and {pct(mid['under30 (%)'].max(), 1)} ({pct(mid['under30 (%)'].min())} to {pct(mid['under30 (%)'].max())} rounded).
After 2023 (incomplete years): {", ".join(f"{y} {pct(pm.loc[y, 'under30 (%)'], 1)}" for y in pm.index[pm.index > 2023])}.
Hires with UNSPECIFIED age left out: {", ".join(f"{y}: {n(c)}" for y, c in pm.age_unspecified.items() if c)}.

Fewer young people hired into permanent jobs each year, 2011–2023: roughly {about(gap[2009])} to {about(gap[2008])}
({n(gap[2009])} at the 2009 share of {pct(pm.loc[2009, 'under30 (%)'], 1)}; {n(gap[2008])} at the 2008 share).

Veterans' share of permanent new hires fell from over 40% ({pct(vet_start, 1)} in 2011–2014 combined; by year
{", ".join(pct(x, 1) for x in vet_peak)}) to about {pct(vet_end)} ({pct(vet_end, 1)} in 2022–2023 combined). Field available from 2010 only.""")


def entry_hires_fall_after_2010(d):
    """Post: after 2010 entry-level hiring fell much faster than everything else in 2011, a little faster in 2013 and 2017, and did not get back to the 2010 level until 2020."""
    g, con = d.g, d.con
    FULL = sorted(y_ for y_ in g.cy.unique() if g[g.cy == y_].mo.max() == 12)   # full calendar years
    full = g[g.cy.isin(FULL)].groupby("cy").apply(lambda x: pd.Series({"new_hires": x.n.sum(), "entry_hires": x.loc[x.entry, "n"].sum(),
        "entry_hires_under25": x.loc[x.entry & x.u25, "n"].sum(), "hires_with_no_category_filed": x.loc[x.category_filed.isna(), "n"].sum()}), include_groups=False)
    full = full.assign(other=full.new_hires - full.entry_hires)
    # Second check, from the raw files, every full calendar year from 2010 (the first year with a filed category).
    rl = con.execute(f"""SELECT cy, sum(cnt) AS new_hires, sum(cnt) FILTER (WHERE {d.entry_sql}) AS entry_hires, sum(cnt) FILTER (WHERE {d.entry_sql} AND {d.u25_sql}) AS entry_hires_under25
    FROM raw WHERE cy >= 2010 AND cy <= {max(FULL)} GROUP BY cy ORDER BY cy""").df().set_index("cy")
    assert (rl.values == full.loc[2010:, ["new_hires", "entry_hires", "entry_hires_under25"]].values).all(), "raw and grouped file disagree on entry-level hires by year"
    fall = lambda c, y: 100 * (1 - full.loc[y, c] / full.loc[y - 1, c])
    ratio = {y: fall("entry_hires", y) / fall("other", y) for y in (2011, 2013, 2017)}
    back = full.loc[2011:].index[full.loc[2011:, "entry_hires"] >= full.loc[2010, "entry_hires"]].min()
    assert full.loc[2010, "hires_with_no_category_filed"] == 0 and full.loc[2011, "hires_with_no_category_filed"] == 0
    assert 18 <= fall("other", 2011) <= 23, "'only by about a fifth' no longer holds"
    assert ratio[2011] > 1.8 and ratio[2013] < 1.6 and ratio[2017] < 1.6 and ratio[2013] > 1 and ratio[2017] > 1, "'only a little faster' no longer holds"
    assert back == 2020, "'took until 2020' no longer holds"
    say(f"""Entry-level hires (GS-5/7 professional and administrative), calendar years: {n(full.loc[2010, 'entry_hires'])} in 2010,
{n(full.loc[2011, 'entry_hires'])} in 2011; under 25, {n(full.loc[2010, 'entry_hires_under25'])} and {n(full.loc[2011, 'entry_hires_under25'])}.
All other new hires: {n(full.loc[2010, 'other'])} and {n(full.loc[2011, 'other'])}, down {pct(fall('other', 2011), 1)}.
Entry-level fall divided by all-other fall: 2011 {ratio[2011]:.2f} (entry {pct(fall('entry_hires', 2011), 1)}); 2013 {ratio[2013]:.2f}
(entry {pct(fall('entry_hires', 2013), 1)}, other {pct(fall('other', 2013), 1)}); 2017 {ratio[2017]:.2f} (entry {pct(fall('entry_hires', 2017), 1)},
other {pct(fall('other', 2017), 1)}). First full year back at the 2010 level: {back} ({n(full.loc[back, 'entry_hires'])}).""")


# ---- Pathways never came close to replacing FCIP; Agencies mostly buy entry-level work instead -----------------
def pathways_applications_example(d):
    """Partnership for Public Service interviews with federal HR chiefs, 2014, quoted from config."""
    PW = d.POL["pathways"]
    say(f"""Partnership for Public Service interviews with federal HR chiefs, 2014: {PW['applications_example']} ({PW['chco_survey']}).""")


def leidos_interns(d, pw, u25_ent):
    """Post: Leidos alone had more interns than Pathways hired this year (same months)."""
    CMP = d.E["compare_years"]
    ld = {c["firm"]: c for c in d.cfg["contractors"]}["Leidos"]
    assert ld["interns"] > pw.loc[CMP[1], "INTERN"], "'Leidos alone had more interns than Pathways hired' no longer holds"
    say(f"""Leidos: {ld['interns_when']} interns, {n(ld['interns'])} ({ld['source']}). Pathways intern hires, {d.WINDOW} {CMP[1]}: {n(pw.loc[CMP[1], 'INTERN'])}.

Under-25 entry-level federal hires a year, {d.POOL}: about {about(u25_ent)}.""")


# ---- Hiring during the freeze, and the ICE footnote -------------------------------------------------------------
def freeze_entry_vs_other(d):
    """Post: "in January through October of this year, entry-level hiring was 39% below the same months of 2024, against 30% for everything else.\""""
    g, con, Y0, Y1, WM = d.g, d.con, d.Y0, d.Y1, d.WM
    w = g[g.mo.le(WM)]
    def fall_(sel):
        a_, b_ = w.loc[sel & w.cy.eq(Y0), "n"].sum(), w.loc[sel & w.cy.eq(Y1), "n"].sum()
        return a_, b_, 100 * (1 - b_ / a_)
    fe, fo = fall_(w.entry), fall_(~w.entry)
    # Second check: raw files, entry-level and all new hires in the same months.
    rf = con.execute(f"""SELECT cy, sum(cnt) FILTER (WHERE {d.entry_sql}) AS entry, sum(cnt) AS total FROM raw
    WHERE cy IN ({Y0}, {Y1}) AND mo <= {WM} GROUP BY cy""").df().set_index("cy")
    assert (rf.loc[Y0, "entry"], rf.loc[Y1, "entry"]) == fe[:2] and rf.loc[Y0, "total"] - rf.loc[Y0, "entry"] == fo[0] and rf.loc[Y1, "total"] - rf.loc[Y1, "entry"] == fo[1], "raw and grouped file disagree"
    assert round(fe[2]) == 39 and round(fo[2]) == 30, "'39% below ... against 30%' no longer holds"
    say(f"""{d.WINDOW} {Y1} against {d.WINDOW} {Y0}: entry-level hires {n(fe[0])} to {n(fe[1])}, down {pct(fe[2], 1)};
all other new hires {n(fo[0])} to {n(fo[1])}, down {pct(fo[2], 1)}. Raw-file check matches.""")


def _ice_by_agency(d):
    """new_hires_by_agency.parquet with the entry flag and an ICE flag; must agree with the main grouped file in 2024 and 2025."""
    g, E, EN, OVR = d.g, d.E, d.EN, d.OVR
    D = pd.read_parquet(ROOT / "data/new_hires_by_agency.parquet")
    D = D.assign(cy=D.eff.str[:4].astype(int), mo=D.eff.str[4:6].astype(int), ice=D.agency_subelement.eq(E["ice_subelement"]))
    Dcat = D.occupational_category_code.fillna("").str.strip().replace("", np.nan)
    D["entry"] = (D.occupational_series_code.map(OVR).fillna(Dcat).isin(EN["categories"])
                  & D.pay_plan_code.isin(EN["pay_plans"]) & pd.to_numeric(D.grade, errors="coerce").isin(EN["grades"]))
    for y_ in (2024, 2025):   # the two grouped files must agree
        assert D.loc[D.cy.eq(y_) & D.entry, "n"].sum() == g.loc[g.cy.eq(y_) & g.entry, "n"].sum() and D.loc[D.cy.eq(y_), "n"].sum() == g.loc[g.cy.eq(y_), "n"].sum()
    return D


def ice_footnote(d):
    """Post footnote: "ICE hired about 5,000 people into entry-level jobs in the second half of 2025, nearly half of that year's entry-level hires.
    Without ICE, entry-level hiring fell 67% that year, against 54% for everything else." (Needs the agency, so it uses new_hires_by_agency.parquet.)"""
    con, ICE = d.con, d.E["ice_subelement"]
    D = _ice_by_agency(d)
    s = lambda m: D.loc[m, "n"].sum()
    ice_h2, ice_yr, ent25 = s(D.cy.eq(2025) & D.entry & D.ice & D.mo.ge(7)), s(D.cy.eq(2025) & D.entry & D.ice), s(D.cy.eq(2025) & D.entry)
    ex = 100 * (1 - s(D.cy.eq(2025) & D.entry & ~D.ice) / s(D.cy.eq(2024) & D.entry & ~D.ice))
    oth = 100 * (1 - s(D.cy.eq(2025) & ~D.entry) / s(D.cy.eq(2024) & ~D.entry))
    ri = con.execute(f"""SELECT sum(cnt) FILTER (WHERE mo >= 7) AS h2, sum(cnt) AS yr FROM raw
    WHERE cy = 2025 AND agency_subelement = '{ICE}' AND {d.entry_sql}""").fetchone()
    assert_matches(ri, (ice_h2, ice_yr), "raw and grouped file disagree on ICE")
    rx = con.execute(f"""SELECT cy, sum(cnt) FILTER (WHERE {d.entry_sql} AND agency_subelement IS DISTINCT FROM '{ICE}') AS e_ex, sum(cnt) FILTER (WHERE ({d.entry_sql}) IS NOT TRUE) AS oth,
    sum(cnt) FILTER (WHERE {d.entry_sql}) AS e FROM raw WHERE cy IN (2024, 2025) GROUP BY cy""").df().set_index("cy")
    assert_matches([rx.loc[2025, "e_ex"], rx.loc[2024, "e_ex"], rx.loc[2025, "oth"], rx.loc[2024, "oth"], rx.loc[2025, "e"]],
                   [s(D.cy.eq(2025) & D.entry & ~D.ice), s(D.cy.eq(2024) & D.entry & ~D.ice), s(D.cy.eq(2025) & ~D.entry), s(D.cy.eq(2024) & ~D.entry), ent25],
                   "raw and grouped file disagree on entry-level hiring outside ICE")
    assert 4500 <= ice_h2 <= 5500 and 40 <= 100 * ice_h2 / ent25 < 50 and round(ex) == 67 and round(oth) == 54, "ICE footnote no longer holds"
    say(f"""ICE ({ICE.title()}), 2025: {n(ice_h2)} entry-level hires in July–December ({n(ice_yr)} in the full year), against {n(ent25)}
entry-level hires government-wide in 2025 ({pct(100 * ice_h2 / ent25, 1)}; full year {pct(100 * ice_yr / ent25, 1)}).
2024 to 2025: entry-level hiring outside ICE fell {pct(ex, 1)}; all other new hires fell {pct(oth, 1)}. Raw-file check matches.""")
