"""Search scraped USAJobs ad text for 5 USC 3115 (college graduates) / 3116 (students) authority wording.
DuckDB does the regex inside the query and streams, so only matching rows reach Python (low memory).
Reads the postings at the revision pinned in config.yaml (postings.revision), like every other postings number in this repo.
usage: python authority_3115/scan.py OUT.csv MONTH [MONTH ...]   (e.g. 2024_10)"""
import sys,pathlib,duckdb,pandas as pd,yaml
cfg=yaml.safe_load(open(pathlib.Path(__file__).resolve().parent.parent/"config.yaml"))["postings"]
P3115=r"315\.614|5\s*U\.?S\.?C\.?\s*(§\s*)?3115|college graduate hiring authority|college graduate (appointment )?authority|public law 115-232|P\.?L\.? 115-232"
P3116=r"316\.9\d\d|5\s*U\.?S\.?C\.?\s*(§\s*)?3116|post-?secondary student"
PATH=r"pathways|recent graduates program"
ID="usajobsControlNumber,announcementNumber,positionTitle,hiringDepartmentName,hiringAgencyName,hiringSubelementName,positionOpenDate,minimumGrade,maximumGrade,payScale,occupationalSeries,whoMayApply,hiringPaths"
TXT="jobSummary,requirements,conditionsOfEmployment,qualificationSummary,additionalInformation,howToApply,howYouWillBeEvaluated,education,majorDuties,benefits,requiredDocuments,text,whoMayApply"
con=duckdb.connect(); con.execute("install httpfs;load httpfs;set memory_limit='2GB';set threads=2;")
B=f"hf://datasets/{cfg['hf_dataset']}@{cfg['revision']}/data/"
cat=" || ' \n ' || ".join(f"coalesce(cast({c} as varchar),'')" for c in TXT.split(","))
out=[];n=0
for g in sys.argv[2:]:
    try:
        src=f"read_parquet('{B}{g}.parquet')"
        k=con.sql(f"select count(*) from {src}").fetchone()[0]
        q=f"""with t as (select {ID}, {cat} as adtxt from {src})
        select {ID},
          regexp_matches(adtxt,'{P3115}','i') as match3115, regexp_matches(adtxt,'{P3116}','i') as match3116,
          regexp_matches(adtxt,'{PATH}','i') as pathways_word,
          array_to_string(list_distinct(list_transform(regexp_extract_all(adtxt,'(?i)({P3115}|{P3116})'),x->lower(x))),' | ') as matched,
          replace(regexp_extract(adtxt,'(?is).{{0,150}}({P3115}|{P3116}).{{0,150}}'),chr(10),' ') as snippet
        from t where regexp_matches(adtxt,'{P3115}|{P3116}','i')"""
        df=con.sql(q).df()
    except Exception as e:
        print("SKIPPED",g,str(e)[:120],flush=True); continue
    n+=k; out.append(df); print(g,k,"rows scanned;",len(df),"matches",flush=True)
res=pd.concat(out) if out else pd.DataFrame()
res.to_csv(sys.argv[1],index=False); print("rows scanned",n,"matches",len(res))
