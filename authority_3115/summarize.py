"""Clean the raw scan output: strict 3115/3116 definitions, dedupe by announcement, count by agency and fiscal year.
usage: python authority_3115/summarize.py SCAN_DIR OUT_DIR"""
import sys,glob,re,pandas as pd
S3115=re.compile(r"college graduate (hiring )?(appointment )?authority|315\.614|5\s*u\.?s\.?c\.?\s*(§\s*)?3115",re.I)
S3116=re.compile(r"316\.9\d\d|5\s*u\.?s\.?c\.?\s*(§\s*)?3116",re.I)
d=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(sys.argv[1]+"/*.csv"))])
n0=len(d)
d["s3115"]=d.matched.fillna("").map(lambda m:bool(S3115.search(m)))
d["s3116"]=d.matched.fillna("").map(lambda m:bool(S3116.search(m)))
d["plonly"]=~d.s3115&~d.s3116&d.matched.fillna("").str.contains("115-232")
d["studentonly"]=~d.s3115&~d.s3116&~d.plonly
d["open"]=pd.to_datetime(d.positionOpenDate,errors="coerce")
d["fy"]=d.open.dt.year+(d.open.dt.month>=10)
d=d.sort_values("open").drop_duplicates("announcementNumber")  # earliest-seen row per announcement
print("raw rows",n0,"unique announcements",len(d),"| missing open date",d.open.isna().sum())
print("strict 3115:",d.s3115.sum()," strict 3116 (cite only):",d.s3116.sum()," both:",(d.s3115&d.s3116).sum(),
      "| PL115-232 only (dropped):",d.plonly.sum()," bare 'post-secondary student' only (dropped):",d.studentonly.sum())
k=d[d.s3115|d.s3116].copy(); k["auth"]=k.apply(lambda r:"3115"if r.s3115 else"3116",axis=1)
k.to_csv(sys.argv[2]+"/hits_strict.csv",index=False)
print(k.groupby(["fy","auth"]).size().unstack(fill_value=0))
print(k.groupby("fy").hiringDepartmentName.nunique().rename("departments"))
t=k[k.s3115].groupby(["hiringDepartmentName","hiringAgencyName","fy"]).size().unstack(fill_value=0); t["total"]=t.sum(axis=1)
t.sort_values("total",ascending=False).to_csv(sys.argv[2]+"/by_agency_fy_3115.csv"); print(t.sort_values("total",ascending=False).head(25))
print("sub-agencies with 3115 ads:",len(t),"| departments:",k[k.s3115].hiringDepartmentName.nunique())
