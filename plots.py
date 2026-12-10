"""One function per figure in the post, plus the small plotting helpers they share. Used by figures.ipynb.
Every function takes `d`, the namespace from nfd.load(raw=False), after plots.setup(d)."""
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
import numpy as np
import pandas as pd

import nfd
from nfd import ROOT

num = lambda v: f"{v:,.0f}"
thousands = mt.StrMethodFormatter("{x:,.0f}")


# ---- setup and helpers ------------------------------------------------------------------------------------------
def setup(d):
    """Plot style from config, and the columns and constants the figures use, added to `d`."""
    d.C = C = d.cfg["charts"]
    d.PAL, d.MUTED = C["colors"], C["muted"]
    plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                         "axes.titleweight": "bold", "axes.titlelocation": "left", "text.color": C["ink"],
                         "axes.labelcolor": C["ink_secondary"], "xtick.color": C["ink_secondary"], "ytick.color": C["ink_secondary"],
                         "axes.edgecolor": "#cccccc", "axes.grid": True, "grid.color": "#eeeeee", "axes.axisbelow": True})
    g = d.g
    g["prof_admin"] = g.category.isin(d.EN["categories"])
    g["in_window"] = g.mo <= d.WM
    d.AGES = list(d.E["age_groups"])
    d.FULL = sorted(y for y in g.cy.unique() if g[g.cy == y].mo.max() == 12)     # full calendar years
    d.CMP = d.E["compare_years"]
    d.SRC = "Source: OPM EHRI accessions, new hires only. "
    d.ENTRY_DEF = "Entry-level: professional or administrative work at GS-5 or GS-7."
    print("files through", g.eff.max(), "| window", d.WINDOW, "| full years", d.FULL[0], "-", d.FULL[-1])


def save(d, fig, name, note):
    """Add the source note under the figure and write figures/<name>.png."""
    fig.text(0.01, -0.02, note, fontsize=8, color=d.C["ink_secondary"], va="top")
    fig.tight_layout(); fig.savefig(ROOT / "figures" / f"{name}.png", bbox_inches="tight")


def heat(d, df, title, name, note, fmt=num, by_column=False, width=1.3):
    """A table drawn as a heatmap: every cell shows its value; shading is relative to the largest value (in its column if by_column)."""
    v = df.values.astype(float)
    top = np.nanmax(v, axis=0, keepdims=True) if by_column else np.nanmax(v)
    fig, ax = plt.subplots(figsize=(3.2 + width * df.shape[1], 1.1 + 0.42 * df.shape[0]))
    ax.imshow(v / top, cmap="Blues", vmin=0, vmax=1.7, aspect="auto")
    for i in range(v.shape[0]):
        for j in range(v.shape[1]):
            ax.text(j, i, "" if np.isnan(v[i, j]) else fmt(v[i, j]), ha="center", va="center", fontsize=9, color=d.C["ink"])
    ax.set_xticks(range(df.shape[1])); ax.set_xticklabels(df.columns); ax.xaxis.tick_top()
    ax.set_yticks(range(df.shape[0])); ax.set_yticklabels(df.index)
    ax.grid(False); ax.tick_params(length=0)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(title, pad=28)
    save(d, fig, name, note)


# ---- New hires (OPM EHRI accessions) ----------------------------------------------------------------------------
def entry_hires_by_year(d):
    """Entry-level hires in each full calendar year, with their share of all new hires, and the pooled-years average."""
    g, C, PAL, MUTED, P0, P1 = d.g, d.C, d.PAL, d.MUTED, d.P0, d.P1
    by = g[g.cy.isin(d.FULL)].groupby("cy").apply(lambda x: pd.Series({"entry": x.n[x.entry].sum(), "all": x.n.sum()}), include_groups=False)
    avg = by.loc[P0:P1, "entry"].mean(); avg_share = 100 * by.loc[P0:P1, "entry"].sum() / by.loc[P0:P1, "all"].sum()
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.bar(by.index, by.entry, color=[PAL[0] if P0 <= y <= P1 else MUTED for y in by.index])
    for y, r in by.iterrows():
        ax.text(y, r.entry + 250, num(r.entry), ha="center", fontsize=7, color=C["ink"])
        ax.text(y, 500, f"{100 * r.entry / r['all']:.1f}%", ha="center", fontsize=7, color=C["ink"], rotation=90, va="bottom")
    ax.plot([P0 - 0.45, P1 + 0.45], [avg, avg], color=C["ink"], lw=1, ls="--")
    ax.text(P0 - 0.6, avg, f"{P0}-{P1} average: {num(avg)} a year,\n{avg_share:.1f}% of all new hires ", ha="right", va="center", fontsize=8)
    ax.yaxis.set_major_formatter(thousands); ax.grid(axis="x", visible=False); ax.set_xticks(by.index[::2])
    ax.set_title("Entry-level professional hires by year")
    save(d, fig, "entry_hires_by_year", d.SRC + d.ENTRY_DEF + " Full calendar years. Inside each bar: share of that year's new hires.\n"
         "Files before 2010 carry no occupational category; those years use each series' usual category in later files.")


def entry_hires_same_months(d):
    """The same hires over January through the latest month, comparison years."""
    g, CMP = d.g, d.CMP
    w = g[g.in_window & g.entry & g.cy.isin(CMP)].groupby("cy").n.sum()
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.bar(w.index.astype(str), w.values, color=d.PAL[0])
    for i, (y, v) in enumerate(w.items()):
        ax.text(i, v + 200, num(v) + ("" if y == CMP[0] else f"\n({100 * (v / w[CMP[0]] - 1):+.0f}% vs {CMP[0]})"), ha="center", fontsize=9)
    ax.set_ylim(0, w.max() * 1.2); ax.yaxis.set_major_formatter(thousands); ax.grid(axis="x", visible=False)
    ax.set_title(f"Entry-level professional hires, {d.WINDOW}")
    save(d, fig, "entry_hires_same_months", d.SRC + d.ENTRY_DEF)


def hires_by_job_type_and_age(d):
    """Every new hire in one job type, by age group, pooled years, per year; and each age group's mix (two heatmaps)."""
    g, E, EN, P0, P1, AGES = d.g, d.E, d.EN, d.P0, d.P1, d.AGES
    occ = g.category.map(E["occupational_categories"]).fillna("Unknown")
    gs_pa = g.prof_admin & g.pay_plan_code.isin(EN["pay_plans"])
    ENTRY_LABEL = f"Entry-level professional (GS-{EN['grades'][0]}/{EN['grades'][1]})"
    g["job_type"] = np.select(
        [g.occupational_series.fillna("").str.contains(E["student_trainee_text"], regex=False), g.entry, gs_pa & (g.gr == EN["next_grade"]), g.prof_admin],
        ["Student trainee", ENTRY_LABEL, f"Professional/administrative, GS-{EN['next_grade']}", "Professional/administrative, other grades and pay plans"], default=occ)
    pool = g[g.cy.between(P0, P1)]
    jt = pool.pivot_table(index="job_type", columns="age_group", values="n", aggfunc="sum", fill_value=0) / d.NY
    jt["All ages"] = jt.sum(axis=1)
    jt = jt.drop(index="Unknown", errors="ignore").sort_values("All ages", ascending=False)[AGES + ["All ages"]]
    heat(d, jt, f"New hires per year by job type and age, {P0}-{P1}", "hires_by_job_type_and_age", d.SRC + d.ENTRY_DEF +
         " Job types other than student trainee and\nprofessional/administrative are OPM's occupational categories. Yearly average of full calendar years.", by_column=True)
    sh = 100 * jt / jt.sum()
    heat(d, sh, f"Share of each age group's new hires by job type, {P0}-{P1} (%)", "job_type_share_by_age", d.SRC + d.ENTRY_DEF +
         " Each column adds to 100.", fmt=lambda v: f"{v:.1f}%", by_column=True)


def permanent_share_by_age(d):
    """Permanent appointments by age group, pooled years."""
    g, E, AGES, P0, P1 = d.g, d.E, d.AGES, d.P0, d.P1
    pool = g[g.cy.between(P0, P1)]
    perm = pool[pool.age_group.isin(AGES)].assign(p=lambda x: x.appointment_type_code.isin(E["permanent_appointment_codes"]))
    ps = 100 * perm[perm.p].groupby("age_group").n.sum() / perm.groupby("age_group").n.sum()
    ps = ps.reindex(AGES)
    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    ax.barh(ps.index[::-1], ps.values[::-1], color=[d.MUTED, d.MUTED, d.PAL[0]])
    for i, v in enumerate(ps.values[::-1]):
        ax.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlim(0, 100); ax.xaxis.set_major_formatter(mt.PercentFormatter(decimals=0)); ax.grid(axis="y", visible=False)
    ax.set_title(f"New hires on permanent appointments, {P0}-{P1}")
    save(d, fig, "permanent_share_by_age", d.SRC + "Permanent: OPM appointment types labeled permanent. The rest are temporary, term and other nonpermanent appointments.")


def entry_analyst_hires(d):
    """Management and program analysts hired at the entry grades, by age, comparison years, same months."""
    g, E, EN, AGES = d.g, d.E, d.EN, d.AGES
    a = g[g.in_window & g.cy.isin(d.CMP) & g.occupational_series_code.isin(E["analyst_series"]) & g.pay_plan_code.isin(EN["pay_plans"]) & g.gr.isin(EN["grades"])]
    at = a.pivot_table(index="cy", columns="age_group", values="n", aggfunc="sum", fill_value=0).reindex(columns=AGES, fill_value=0)
    at["All ages"] = at.sum(axis=1); at.index = at.index.astype(str)
    heat(d, at, f"Management and program analysts hired at GS-{EN['grades'][0]} or GS-{EN['grades'][1]}, {d.WINDOW}", "entry_analyst_hires",
         d.SRC + f"Series {', '.join(E['analyst_series'])}.")


def entry_hires_by_appointment_type(d):
    """Entry-level hires by appointment type, full calendar years (stacked bars)."""
    g, E, C = d.g, d.E, d.C
    grp = {c: k for k, v in E["appointment_groups"].items() for c in v}
    e = g[g.entry & g.cy.isin(d.FULL)].assign(appt=lambda x: x.appointment_type_code.map(grp).fillna("Other appointment types"))
    ap = e.pivot_table(index="cy", columns="appt", values="n", aggfunc="sum", fill_value=0)[list(E["appointment_groups"]) + ["Other appointment types"]]
    PF = C["post_figures"]; cols, labels, MK = PF["appointment_type"], PF["appointment_labels"], PF["appointment_marker"]
    fig, ax = plt.subplots(figsize=(10, 4.6)); bot = np.zeros(len(ap)); tot = ap.sum(axis=1)
    for k, col, lab in zip(ap.columns, cols, labels):
        ax.bar(ap.index, ap[k], bottom=bot, color=col, label=lab, width=0.84, edgecolor="white", linewidth=1)
        bot += ap[k].values
    for y, v in ap[ap.columns[0]].items():   # the first group's count inside its segment, where it fits
        if v >= 0.07 * tot.max():
            ax.text(y, v / 2, num(v), ha="center", va="center", fontsize=6.5, color="white")
    for y, v in tot.items():
        ax.text(y, v + tot.max() * 0.012, num(v), ha="center", va="bottom", fontsize=7, color=C["ink_secondary"])
    ax.axvline(MK["year"] - 0.5, color=C["ink_secondary"], lw=0.8, ls=(0, (3, 3)))
    ax.text(MK["year"] - 0.4, tot.max() * 1.02, MK["text"], fontsize=8, color=C["ink_secondary"], va="top")
    ax.set_ylim(0, tot.max() * 1.1); ax.set_xlim(ap.index.min() - 0.6, ap.index.max() + 0.6)
    ax.yaxis.set_major_formatter(thousands); ax.grid(axis="x", visible=False); ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0); ax.set_xticks(ap.index[::2])
    ax.legend(frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=4, handlelength=1, handleheight=1, columnspacing=1.4, borderaxespad=0.2)
    ax.set_title("Entry-level professional hires by appointment type", pad=24)
    save(d, fig, "entry_hires_by_appointment_type", d.SRC + d.ENTRY_DEF + " Full calendar years. Above each bar: all entry-level hires that year.\n"
         "Other Schedule B authorities used the same appointment type as the Federal Career Intern Program.")


def pathways_hires_figures(d):
    """Pathways hires by type, comparison years, same months (heatmap); and all four together against the first year (bars)."""
    E, CMP = d.E, d.CMP
    pw = pd.read_parquet(ROOT / "data/pathways_hires.parquet")
    pw["yr"] = pw.eff.str[:4].astype(int)
    pw = pw[(pw.eff.str[4:].astype(int) <= d.WM) & pw.yr.isin(CMP)]
    pt = pw.pivot_table(index="pathways_group", columns="yr", values="n", aggfunc="sum", fill_value=0).reindex(list(E["pathways_labels"])).fillna(0)
    pt.index = [E["pathways_labels"][k] for k in pt.index]; pt.loc["All four"] = pt.sum(); pt.columns = pt.columns.astype(str)
    heat(d, pt, f"Pathways hires, {d.WINDOW}", "pathways_hires_by_type", d.SRC + "Type is OPM's pathways_group field.", by_column=False)
    tot = pt.loc["All four"]
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.bar(tot.index, tot.values, color=d.PAL[0])
    for i, v in enumerate(tot.values):
        ax.text(i, v + 150, num(v) + ("" if i == 0 else f"\n({100 * v / tot.iloc[0]:.0f}% of {tot.index[0]})"), ha="center", fontsize=9)
    ax.set_ylim(0, tot.max() * 1.22); ax.yaxis.set_major_formatter(thousands); ax.grid(axis="x", visible=False)
    ax.set_title(f"All Pathways hires, {d.WINDOW}")
    save(d, fig, "pathways_hires_total", d.SRC + "Interns, recent graduates, student trainees and Presidential Management Fellows.")


def hires_age_20_24_by_grade(d):
    """New hires in one age bracket by GS grade, one full year, with the share that started at or below one grade.
    Returns what the Schedule D version of the chart needs."""
    g, E, C = d.g, d.E, d.C
    G = E["grade_chart"]; FC = C["post_figures"]["grade_chart"]; TOP = FC["through_grade"]
    x = g[(g.cy == G["year"]) & g.age_bracket.isin(G["age_brackets"])]
    on_gs = x.pay_plan_code.isin(E["gs_like_pay_plans"]) & x.gr.between(1, 15)
    gt = x[on_gs].groupby("gr").n.sum().reindex(range(1, 16), fill_value=0)
    share = 100 * gt.loc[:TOP].sum() / gt.sum()
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    ax.bar(gt.index, gt.values, color=[FC["through"] if i <= TOP else FC["above"] for i in gt.index], edgecolor="white", linewidth=0.8)
    for i, v in gt.items():
        ax.text(i, v + 60, num(v), ha="center", fontsize=8)
    ax.text(0.98, 0.92, f"Started at GS-{TOP} or below: {share:.0f}%\n({num(gt.loc[:TOP].sum())} of {num(gt.sum())})",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=C["ink"])
    ax.set_xticks(gt.index); ax.set_xticklabels([f"GS-{int(i)}" for i in gt.index], fontsize=8)
    ax.yaxis.set_major_formatter(thousands); ax.grid(axis="x", visible=False)
    label = " and ".join(G["age_brackets"]).replace("-", " to ")
    ax.set_title(f"New federal hires aged {label}, by grade, {G['year']}")
    save(d, fig, "hires_age_20_24_by_grade", d.SRC + f"Calendar {G['year']}. General Schedule and equivalent pay plans. Above each bar: all hires at that grade.\n"
         f"{num(x.n.sum() - x.n[on_gs].sum())} more hires in this age bracket were on other pay plans (wage grade, TSA, FAA and so on).")
    print(f"GS-{TOP} or below: {share:.2f}% ({num(gt.loc[:TOP].sum())} of {num(gt.sum())})")
    return x, on_gs, gt, label


def hires_age_20_24_by_grade_schedule_d(d, x, on_gs, gt, label):
    """The same hires and grades, split into Schedule D (Pathways) appointments and everything else."""
    E, C = d.E, d.C
    G = E["grade_chart"]; TOP = C["post_figures"]["grade_chart"]["through_grade"]
    FA = C["post_figures"]["grade_by_appointment"]
    sd = x[on_gs].appointment_type_code.isin(E["trainee"]["schedule_d_codes"])
    st_ = x[on_gs].assign(k=np.where(sd, "Schedule D", "Other")).pivot_table(index="gr", columns="k", values="n", aggfunc="sum").reindex(range(1, 16)).fillna(0)
    st_.index.name = "grade_n"   # the label the printed table has always had
    assert (st_.sum(axis=1).values == gt.values).all(), "the split does not add up to the by-grade chart"
    low = st_.loc[:TOP].sum()
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.bar(st_.index, st_["Schedule D"], color=FA["schedule_d"], edgecolor="white", linewidth=0.8, label="Schedule D (Pathways)")
    ax.bar(st_.index, st_["Other"], bottom=st_["Schedule D"], color=FA["other"], edgecolor="white", linewidth=0.8, label="All other appointments")
    for i, row in st_.iterrows():
        total = row.sum()
        ax.text(i, total + 60, num(total), ha="center", fontsize=8)
        if row["Schedule D"] >= 300:
            ax.text(i, row["Schedule D"] / 2, num(row["Schedule D"]), ha="center", va="center", fontsize=8, color=C["ink"])
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    ax.text(0.98, 0.76, f"Started at GS-{TOP} or below: {num(low.sum())}\nof them on Schedule D: {num(low['Schedule D'])} ({100 * low['Schedule D'] / low.sum():.0f}%)",
            transform=ax.transAxes, ha="right", va="top", fontsize=9, color=C["ink"])
    ax.set_xticks(st_.index); ax.set_xticklabels([f"GS-{int(i)}" for i in st_.index], fontsize=8)
    ax.yaxis.set_major_formatter(thousands); ax.grid(axis="x", visible=False)
    ax.set_title(f"New federal hires aged {label}, by grade and appointment, {G['year']}")
    save(d, fig, "hires_age_20_24_by_grade_schedule_d", d.SRC + f"Calendar {G['year']}. General Schedule and equivalent pay plans. Above each bar: all hires at that grade.\n"
         "Inside a bar: Schedule D hires, where 300 or more.")
    print(st_.astype(int).T.to_string())


def under25_gs14_by_year(d):
    """Hires under 25 at one high grade, by year, same months, with the part in the listed series."""
    g, E, C = d.g, d.E, d.C
    HG = E["high_grade"]; FC14 = C["post_figures"]["under25_gs14"]
    x = g[g.in_window & (g.cy >= HG["first_year"]) & (g.age_group == "Under 25") & g.pay_plan_code.isin(E["gs_like_pay_plans"]) & (g.gr == HG["grade"])]
    yrs = range(HG["first_year"], d.LAST + 1)
    allh = x.groupby("cy").n.sum().reindex(yrs, fill_value=0)
    ins = x[x.occupational_series_code.isin(HG["series"])].groupby("cy").n.sum().reindex(yrs, fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar(allh.index, allh - ins, color=FC14["other"], label="Other series")
    ax.bar(allh.index, ins, bottom=allh - ins, color=FC14["series"], label=f"Information technology management ({', '.join(HG['series'])})")
    for y in yrs:
        ax.text(y, allh[y] + 2, f"{num(allh[y])}" + (f" ({num(ins[y])} IT)" if allh[y] else ""), ha="center", fontsize=8)
    ax.set_xticks(list(yrs)); ax.grid(axis="x", visible=False); ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title(f"New hires under 25 at GS-{HG['grade']}, {d.WINDOW} of each year")
    save(d, fig, "under25_gs14_by_year", d.SRC + "General Schedule and equivalent pay plans.")


# ---- USAJobs postings -------------------------------------------------------------------------------------------
def entry_postings_who_may_apply(d):
    """Entry-level postings by who may apply, by year. A series' category is the one most of its new hires since the first
    posting year carry (with the overrides)."""
    g, P, EN, PAL = d.g, d.PO, d.EN, d.PAL
    ep = pd.read_parquet(ROOT / "data/entry_grade_postings.parquet")
    recent = g[g.cy >= min(P["years"])]
    scat = recent.groupby(["occupational_series_code", "category"]).n.sum().reset_index().sort_values("n") \
        .drop_duplicates("occupational_series_code", keep="last").set_index("occupational_series_code").category
    ep = ep[ep.series.map(scat).isin(EN["categories"])]
    paths = ep.paths.str.split("|").map(lambda p: [q for q in p if q])
    ep["who"] = np.select([paths.map(lambda p: P["public_path"] in p), paths.map(lambda p: any(q in P["pathways_paths"] for q in p)), paths.map(len) == 0],
                          ["Open to the public", "Students or recent graduates only", "No hiring path listed"], default="Restricted to other groups")
    ws = ep.pivot_table(index="year", columns="who", values="control_number", aggfunc="count", fill_value=0)
    order = [c for c in ["Open to the public", "Students or recent graduates only", "Restricted to other groups", "No hiring path listed"] if c in ws]
    pc = 100 * ws[order].div(ws.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(9, 4.2)); bot = np.zeros(len(pc))
    for k, col in zip(order, [PAL[0], PAL[2], PAL[1], "#cfd6de"]):
        ax.bar(pc.index, pc[k], bottom=bot, color=col, label=k, edgecolor="white", linewidth=0.5)
        for y, v, b in zip(pc.index, pc[k], bot):
            if v >= 4:
                ax.text(y, b + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=8, color="white")
        bot += pc[k].values
    for y, v in ws.sum(axis=1).items():
        ax.text(y, 101, num(v), ha="center", fontsize=7)
    ax.set_ylim(0, 107); ax.yaxis.set_major_formatter(mt.PercentFormatter(decimals=0)); ax.grid(False); ax.set_xticks(pc.index)
    ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=2)
    WM = nfd.month_name(P["window_last_month"])
    ax.set_title(f"Entry-level postings on USAJobs by who may apply, January-{WM}")
    save(d, fig, "entry_postings_who_may_apply", "\n\n\nSource: USAJobs historic postings. Professional or administrative series on a GS-type pay plan, lowest grade GS-5 or GS-7.\n"
         "Restricted: current or former federal employees, veterans, military spouses and other groups. Above each bar: postings.")


def department_postings(d):
    """One department, one year: every posting, by who may apply and whether it starts at an entry grade."""
    P, PAL, MUTED = d.PO, d.PAL, d.MUTED
    D = P["department"]
    dp = pd.read_parquet(ROOT / "data/department_postings.parquet")
    dpaths = dp.paths.str.split("|")
    public = dpaths.map(lambda p: P["public_path"] in p)
    internal_only = dpaths.map(lambda p: p == [P["internal_path"]])
    grads_only = dpaths.map(lambda p: p == [P["recent_graduates_path"]])
    students_only = dpaths.map(lambda p: p == [P["students_path"]])
    entry_grade = pd.Series([str(g) in D["entry_grades"].get(pp, []) for pp, g in zip(dp.pay_plan, dp.low_grade)], index=dp.index)
    rows = pd.Series({"All postings": len(dp), "Open only to people inside the agency": internal_only.sum(), "Open to the public": public.sum(),
                      "Open to the public, lowest grade an entry grade": (public & entry_grade).sum(), "Open only to students": students_only.sum(), "Open only to recent graduates": grads_only.sum()})
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ax.barh(rows.index[::-1], rows.values[::-1], color=[PAL[2], PAL[2], PAL[0], PAL[0], MUTED, MUTED])
    for i, v in enumerate(rows.values[::-1]):
        ax.text(v + rows.max() * 0.01, i, num(v), va="center", fontsize=9)
    ax.set_xlim(0, rows.max() * 1.1); ax.xaxis.set_major_formatter(thousands); ax.grid(axis="y", visible=False)
    DM = nfd.month_name(D["last_month"])
    ax.set_title(f"{D['name']} postings on USAJobs, January-{DM} {D['year']}")
    eg = "; ".join(f"{k}-{'/'.join(sorted(set(str(int(x)) if str(x).isdigit() else str(x) for x in v)))}" for k, v in D["entry_grades"].items())
    save(d, fig, "department_postings", f"Source: USAJobs historic postings, by the month a posting opened. Entry grades: {eg} (FG and FV are FAA pay plans).\n"
         "A posting can list several groups; \"only\" means it lists that one alone.")


# ---- PMF finalists ----------------------------------------------------------------------------------------------
def pmf_finalists_by_institution(d):
    """PMF finalists by the institution that issued the advanced degree. Sub-schools of the listed universities are counted together."""
    F = d.cfg["pmf"]
    fin = pd.read_csv(ROOT / "data/pmf_finalist_institutions.csv")
    inst = fin.institution.str.upper().str.strip()
    merged = inst.map(lambda s: next((p for p in F["merge_prefixes"] if s.startswith(p)), s))
    topn = merged.value_counts().head(F["top_n"])
    fig, ax = plt.subplots(figsize=(8, 0.33 * len(topn) + 1))
    ax.barh([s.title() for s in topn.index[::-1]], topn.values[::-1], color=d.PAL[0])
    for i, v in enumerate(topn.values[::-1]):
        ax.text(v + 0.6, i, num(v), va="center", fontsize=9)
    ax.grid(axis="y", visible=False)
    ax.set_title(f"PMF class of {F['class_year']} finalists by graduate institution, top {F['top_n']}")
    save(d, fig, "pmf_finalists_by_institution", f"Source: apply.pmf.gov finalist list, archived copy. {num(len(fin))} finalists listed, from {num(inst.nunique())} institutions as the page names them.\n"
         "The list shows the institution that issued the advanced degree. Schools of " + ", ".join(p.title() for p in F["merge_prefixes"]) + " are counted together.")
