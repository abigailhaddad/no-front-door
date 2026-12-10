"""Denominators for the 3115 scan: all unique USAJobs control numbers by open date, and the public / entry-grade subsets.
usage: python authority_3115/denominator.py HITS.csv OUT.csv   (2024 only; the revision is the one pinned in config.yaml)"""
import sys,pathlib,duckdb,pandas as pd,time,yaml
cfg=yaml.safe_load(open(pathlib.Path(__file__).resolve().parent.parent/"config.yaml"))["postings"]
con=duckdb.connect(); con.execute("install httpfs;load httpfs;set memory_limit='2GB';set threads=2;")
B=f"hf://datasets/{cfg['hf_dataset']}@{cfg['revision']}/data/"
hits=pd.read_csv(sys.argv[1]); con.register("hits",hits[["usajobsControlNumber","announcementNumber","auth"]])
rows=[]
for y in (2024,):
    urls=[f"{B}{y}_{m:02d}.parquet" for m in range(1,13) if not (y==2026 and m>12)]
    for t in range(6):
        try:
            con.execute(f"""create or replace temp table p as select distinct usajobsControlNumber cn, any_value(announcementNumber) an,
              cast(any_value(positionOpenDate) as date) od, any_value(hiringPaths) hp, any_value(minimumGrade) mg, any_value(payScale) ps
              from read_parquet({urls!r}) group by 1""");break
        except Exception as e: print("retry",e); time.sleep(30*(t+1))
    con.execute("""create or replace temp table q as select *, hp like '%"The public"%' pub,
      (hp like '%"The public"%' and ((ps in ('GS','GL','GG','FG') and try_cast(mg as int) in (5,7)) or (ps='FV' and mg='F'))) pub_entry,
      cn in (select cast(usajobsControlNumber as varchar) from hits where auth='3115') h3115 from p""")
    for lab,cond in (("Jan-Oct",f"od>=date '{y}-01-01' and od<=date '{y}-10-31'"),("Jan-Dec to date",f"od>=date '{y}-01-01' and od<=date '{y}-12-31'")):
        r=con.sql(f"select count(*) postings,count(distinct an) announcements,sum(pub::int) pub,sum(pub_entry::int) pub_entry,sum(h3115::int) h3115, sum((h3115 and pub_entry)::int) h3115_pub_entry,max(od) maxopen from q where {cond}").df()
        r.insert(0,"window",lab); r.insert(0,"year",y); rows.append(r); print(r.to_string(header=False))
pd.concat(rows).to_csv(sys.argv[2],index=False)
