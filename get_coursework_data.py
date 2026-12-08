"""Find USAJobs postings that say coursework, transcripts or academic record count for something beyond meeting
minimum qualifications. Used by transcripts.ipynb. Writes:

  data/coursework_flagged_postings.parquet  one row per flagged posting, with the sentences that flagged it
  data/coursework_postings_by_month.csv     all postings (the denominator) and how many mention transcripts
  data/raw/coursework/                      per-month working files (not committed)

Text is read over the network from the pinned HuggingFace revision in config.yaml. Delete data/raw/coursework/ to rerun.
Every rule was written after reading the wordings it matches; they are pattern rules, so they can miss phrasings.
"""
import collections, hashlib, html, json, os, re, time, multiprocessing as mp
from pathlib import Path
import duckdb, pandas as pd, yaml
from huggingface_hub import HfApi, HfFileSystem, get_token

ROOT = Path(__file__).resolve().parent
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())["coursework"]
SRC, REV = CFG["hf_dataset"], CFG["revision"]
WORK = ROOT / "data" / "raw" / "coursework"

SECTIONS = ["education", "qualificationSummary", "requirements", "conditionsOfEmployment",
            "additionalInformation", "howYouWillBeEvaluated", "requiredDocuments", "howToApply", "jobSummary"]
META = ["usajobsControlNumber", "positionOpenDate", "occupationalSeries", "jobCategories", "hiringDepartmentName",
        "hiringAgencyName", "payScale", "minimumGrade", "maximumGrade", "announcementNumber", "positionTitle", "serviceType"]
CW = re.compile(r"(?:semester|quarter|credit|classroom)[\s\-]*(?:hour|hr)s?\b|\b(?:semester|quarter) (?:or|and) |\bcredits? (?:in|of)\b|course[\s\-]*work|\bcourses?\b", re.I)
SME = re.compile(r"(?i:subject[\s\-]*matter[\s\-]*(?:expert|specialist)s?)|\bSMEs?\b|\bSME-QA\b|(?i:qualifications? (?:review )?(?:panel|board)s?\b)|(?i:professional standards board)")
SPLIT = re.compile(r"\n+|[•●▪◦]|(?<=[.!?])\s+(?=[A-Z(\"“])")

def norm(s):
    s = html.unescape(s).replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = re.sub(r"[‐-―]", "-", s).lower()
    return re.sub(r"\s+", " ", s).strip(" -*·:;.")

COURSE_OR_SME = lambda p: CW.search(p) or SME.search(p)
TRANSCRIPT_EVAL = re.compile(r"review|evaluat|assess|\brat(?:e|ed|ing)\b|\brank|\bscor|consider|screen|panel|points?\b", re.I)

ACAD_TERM = re.compile(r"academic[\s\-]+(?:record|achievement|accomplishment|performance|excellence|background|credential|preparation|history|work|stud)|grade[\s\-]*point|\bGPA\b|class (?:rank|standing)|\bclasses\b|curricul(?:um|a)\b(?! vitae)|(?:relevant|related) (?:class|subjects)|areas? of study|field of study", re.I)
ACAD_EVAL = re.compile(r"prefer|desir|ideal|a plus|benefici|advantag|selective|quality ranking|review|evaluat|assess|\brat(?:e|ed|ing)\b|\brank|\bscor|consider|screen|panel|points?\b", re.I)

# any sentence a rule could look at contains one of these
ANY_TERM = re.compile(r"transcript|course|class|academic|semester|credit|grade|gpa|curricul|quarter|subject|\bSMEs?\b|study|qualifications? (?:review )?(?:panel|board)|professional standards", re.I)

# ---- transcript rules ----
T = r"transcript(?:s|\(s\))?"
WHO = r"(?:hiring (?:panel|manager|official|office|committee)|selecting official|selection (?:panel|committee)|search committee|subject[ \-]*matter[ \-]*experts?(?: \(smes?\))?|\bsmes?\b)"
RULES = [  # (label, strength, pattern); first match wins
 ("education considered by hiring panel as an accomplishment (optional)", "explicit",
  rf"education to be considered[^.]{{0,60}}(?:by the hiring (?:panel|official)|accomplishments|highly qualifying)[^.]{{0,160}}{T}|considered by the hiring (?:panel|official)[^.]{{0,140}}highly qualifying[^.]{{0,80}}{T}|to be considered for highly qualifying criteria[^.]{{0,160}}{T}"),
 ("panel, committee, manager or SME reviews transcripts", "explicit",
  rf"(?<!by )\bhiring (?:panel|manager|official|committee)s?\b[^.]{{0,20}}(?:will|may) (?:review|evaluate)[^.]{{0,60}}{T}|{T}[^.]{{0,90}}(?:review|evaluat)(?:ed|wed)? ?by (?:a |the |an )?(?:faculty )?(?:panel of )?{WHO}|{T}[^.]{{0,220}}will be evaluated by a faculty search committee|panel of subject matter experts will review[^.]{{0,80}}{T}|{WHO} (?:will |may )review[^.]{{0,60}}{T}|members of the hiring panel may review|{T}[^.]{{0,60}}assist hiring managers determine|to be considered by the hiring panel[^.]{{0,40}}{T}"),
 ("transcripts used to pick the most or best qualified", "explicit",
  rf"{T}[^.]{{0,90}}will be reviewed to determine if you are among the most highly qualified|review resumes and {T}[^.]{{0,60}}most highly qualified|assess your experience and {T}[^.]{{0,40}}identify the best[ \-]qualified"),
 ("transcripts used for quality ranking or rating", "explicit",
  rf"{T}[^.]{{0,300}}(?:used to determine[^.]{{0,60}}quality ranking)|based on the quality of their resume, {T}|{T}[^.]{{0,60}}determine the relevance and quality of your education|quality ranking factor[^.]{{0,100}}{T}"),
 ("selection may rest on review of resume and transcripts", "explicit", rf"selection may be based solely[^.]{{0,100}}{T}"),
 ("transcript review listed as an assessment step", "explicit", rf"review of {T} and supporting documents|pass the resume/transcript review"),
 ("transcripts forwarded to the hiring panel (use not stated)", "weaker", rf"forwarded to the hiring panel[^.]{{0,80}}{T}|{T}[^.]{{0,60}}forwarded to the hiring panel"),
 ("transcripts evaluated against qualifications and competencies (may be minimum check)", "weaker", rf"{T}[^.]{{0,90}}evaluated against the qualifications, requirements, and competencies|{T}[^.]{{0,60}}reviewed to determine if the education[^.]{{0,60}}reflects the competencies"),
]
RULES = [(a, b, re.compile(p)) for a, b, p in RULES]
# ---- preferred coursework, selective / quality ranking factors ----
PCW = r"(?:course ?work|(?<!training )\b(?:college|university|graduate|undergraduate|academic|upper[ \-](?:level|division)) (?:level )?(?:courses|classes)|\bcourses (?:in|such as)|(?:semester|credit)[ \-]hours? (?:in|of))"
P = r"(?:(?:highly |strongly |is |are )?(?:preferred|desired|desirable|ideal)\b|preference (?:will|may) be given|a (?:strong )?plus\b|(?:highly )?beneficial|advantageous)"
PREF = re.compile(rf"{PCW}[^.;:]{{0,110}}?\b{P}|\b(?:preferred|desired|ideal)(?: candidates?| applicants?)?[^.;]{{0,60}}?{PCW}")
QRF = re.compile(rf"(?:selective (?:placement )?factor|quality[ \-]ranking factor)s?\b[^.]{{0,160}}?{PCW}|{PCW}[^.]{{0,100}}?\bis (?:a )?(?:selective|quality[ \-]ranking) factor")
PREF_NOT = re.compile(r"training courses? (?:is|are)|golf|obstacle course|agility course|delete this|does not (?:have|require)|priority (?:placement|consideration)")
NUMWORD = r"(?:(?:twenty|thirty|forty|fifty|sixty)(?:[ -](?:one|two|three|four|five|six|seven|eight|nine))?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen)"
VAL = dict(zip("one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(), range(1, 20)))
VAL |= dict(zip("twenty thirty forty fifty sixty".split(), (20, 30, 40, 50, 60)))

def clean(s):
    s = html.unescape(s or "").lower().replace("’", "'")
    s = re.sub(rf"\b{NUMWORD}\s*\((\d+)\)", r"\1", s)                       # "six (6)" -> "6"
    s = re.sub(rf"\b({NUMWORD})(?=[ -](?:semester|quarter|credit))", lambda m: str(sum(VAL[w] for w in re.split(r"[ -]", m[1]))), s)
    s = s.replace("coursework", "course work").replace("quantitativemethods", "quantitative methods")
    s = re.sub(r"\b(hrs?)\b", "hours", s)
    return re.findall(r"[a-z0-9]+", s)

def grams(tok): return {tuple(tok[i:i + N]) for i in range(len(tok) - N + 1)}

def grams(tok): return {tuple(tok[i:i + 4]) for i in range(len(tok) - 3)}

# ---- other wording for assessing coursework or academic record ----
OBJ = r"(?:course ?work|(?<!training )courses (?:taken|completed)|classes (?:taken|completed)|(?:college|academic|relevant|related) (?:courses|classes)|academic (?:record|achievement|accomplishment|performance|excellence|background|credential|preparation|history)s?|grade[ \-]point average|\bgpas?\b|class (?:rank|standing))"
V = r"(?:evaluat|assess|rank|scor|rated|rating|review|weigh|consider|compar)(?:s|e|ed|ing)?"
WHO = r"(?:hiring (?:panel|manager|official|committee)s?|selecting official|selection (?:panel|committee|board)|search committee|subject[ \-]*matter[ \-]*experts?|\bsmes?\b|panel)"
BEY = re.compile(r"(?:best[ \-]qualified|(?:most )?highly[ \-]qualified|most qualified|quality (?:categor|rank|group)|relative (?:degree|merit)|how well|degree to which|extent (?:and quality|to which)|will be (?:ranked|rated and ranked|scored)|rank(?:ed)? (?:order|among)|competitive(?:ly)? (?:basis|ranking|evaluat)|selection factors?|evaluation (?:criteria|factors)|" + WHO + ")")
PAT = re.compile(rf"{OBJ}[^.]{{0,140}}?\b{V}|\b{V}[^.]{{0,140}}?{OBJ}")
ALT_DROP = re.compile(r"superior academic achievement|\(saa\)|(?:will|may) be rated (?:in ?eligible|not qualified)|foreign (?:education|degree)|accredit|class rank\w* (?:must|should)? ?be|grade[ \-]point average or class rank|list of courses|transcript.{0,30}must (?:show|include|contain)|priority (?:placement|consideration)|(?:develop|design|deliver|teach|instruct)\w*[^.]{0,40}(?:courses|classes|curricul)")
FLOOR = re.compile(r"grade[ \-]point average(?: \(gpa\))?(?: of)? \d\.\d+ or (?:better|above|higher)|(?:2|3)\.\d+ or (?:better|higher|above) prior to")
EXTRA = [("rating criteria list related coursework", r"criteria include[^.]{0,80}related coursework|meet gpa, related coursework"),
         ("coursework or academics make a candidate highly or best qualified", r"highly qualified candidates will possess[^.]{0,200}(?:course ?work|semester hours)|only applicants with strong academic records[^.]{0,90}will be considered|relevance of the student's course of study[^.]{0,120}academic"),
         ("strong academic credentials preferred", r"preferred qualifications:? strong academic (?:credentials|record)|top academic credentials"),
         ("transcript reviewed for relevant coursework (purpose not stated)", r"transcripts? will be reviewed for relevant course ?work")]

# ---- OPM's own wording, so preferences copied from a qualification standard are counted separately ----
_o = json.loads((ROOT / "sources" / "opm_qualification_standards.json").read_text())
_texts = [r.get(k) for r in _o["series"] for k in ("requirement_text", "associated_group_text", "effective_text")]
_texts += [r["text"] for r in _o["group_standards"].values()] + [_o["engineering_ior"]]
OPM_GRAMS = set().union(*(grams(clean(t)) for t in _texts))

OPTIONAL = "education considered by hiring panel as an accomplishment (optional)"


def classify(p: str, n: str) -> list[str]:
    """Categories for one sentence (p as written, n normalized). Same gates as the exploratory scans."""
    in_first = bool(COURSE_OR_SME(p))
    in_tr = "transcript" in p.lower() and bool(TRANSCRIPT_EVAL.search(p))
    in_ac = bool(ACAD_TERM.search(p) and ACAD_EVAL.search(p))
    if not (in_first or in_tr or in_ac):
        return []
    out = []
    if in_tr:
        for label, strength, pat in RULES:
            if pat.search(n):
                out.append("optional" if label == OPTIONAL else "used_to_assess" if strength == "explicit" else "unclear")
                break
    if re.search("course|class|semester|credit", n):
        for kind, pat in (("selective_or_ranking_factor", QRF), ("preferred", PREF)):
            m = pat.search(n)
            if m and not PREF_NOT.search(m[0]):
                snip = n[max(0, m.start() - 120):m.end() + 80]
                again = pat.search(snip)
                g = grams(clean(again[0] if again else snip))
                from_opm = bool(g) and len(g & OPM_GRAMS) / len(g) >= 0.6
                out.append("preferred_opm_boilerplate" if from_opm else kind)
                break
    if re.search("course|class|academic|grade|gpa", n):
        for part in re.split(r"(?<=[.;])\s+", n):
            if ALT_DROP.search(part):
                continue
            m = PAT.search(part)
            if m and BEY.search(part[max(0, m.start() - 200):m.end() + 200]):
                if not FLOOR.search(part[max(0, m.start() - 160):m.end() + 180]):
                    out.append("used_to_assess")
                break
    if re.search("course|academic", n):
        for label, pat in EXTRA:
            if re.search(pat, n):
                out.append("unclear" if label.startswith("transcript reviewed") else "preferred" if label.startswith("strong academic") else "used_to_assess")
                break
    return out


META = ["usajobsControlNumber", "positionOpenDate", "hiringDepartmentName", "hiringAgencyName", "occupationalSeries", "positionTitle"]


def one_month(path: str):
    month = path.split("/")[-1][:-8]
    done = WORK / f"{month}.all.parquet"
    if done.exists():
        return month, "cached"
    for attempt in range(5):
        try:
            con = duckdb.connect()
            con.execute("SET threads=2")
            con.execute("SET enable_progress_bar=false")
            con.register_filesystem(HfFileSystem(token=get_token()))
            cur = con.execute(f"SELECT {', '.join(META + SECTIONS)} FROM read_parquet('hf://datasets/{SRC}@{REV}/{path}')")
            every, flagged, memo = [], [], {}
            while chunk := cur.fetchmany(2000):
                for row in chunk:
                    r = dict(zip(META + SECTIONS, row))
                    cn, od = str(r["usajobsControlNumber"]), str(r["positionOpenDate"])[:10]
                    every.append((cn, od, any("transcript" in (r[s] or "").lower() for s in SECTIONS)))
                    for sec in SECTIONS:
                        v = r[sec]
                        if not v or not ANY_TERM.search(v):
                            continue
                        for p in SPLIT.split(v):
                            p = (p or "").strip()
                            if not p or not ANY_TERM.search(p):
                                continue
                            if p not in memo:
                                n = norm(p)
                                memo[p] = classify(p, n) if n else []
                            flagged += [(cn, od, k, p[:3000]) + tuple(str(r[m] or "") for m in META[2:]) for k in memo[p]]
            pd.DataFrame(flagged, columns=["cn", "od", "category", "sentence", "department", "agency", "series", "title"]).to_parquet(WORK / f"{month}.flagged.parquet")
            pd.DataFrame(every, columns=["cn", "od", "mentions_transcript"]).to_parquet(done)
            return month, "ok"
        except Exception as e:
            err = repr(e)[:300]
            time.sleep(30 * (attempt + 1))
    return month, "FAILED " + err


CATEGORIES = ["used_to_assess", "preferred", "selective_or_ranking_factor", "optional", "preferred_opm_boilerplate", "unclear"]

if __name__ == "__main__":
    WORK.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in HfApi().list_repo_files(SRC, repo_type="dataset", revision=REV) if re.fullmatch(r"data/\d{4}_\d\d\.parquet", f))
    first, last = (CFG[k].replace("-", "_") for k in ("start_month", "end_month"))
    files = [f for f in files if first <= f[5:-8] <= last]
    months = [f[5:-8] for f in files]
    with mp.get_context("spawn").Pool(4) as pool:
        results = []
        for m, s in pool.imap_unordered(one_month, files):
            print(m, s, flush=True)
            results.append(s)
    if any(s.startswith("FAILED") for s in results):
        raise SystemExit("some months failed; rerun")
    con = duckdb.connect()
    con.execute(f"create table a as select cn, od, bool_or(mentions_transcript) mentions_transcript from read_parquet({[str(WORK / f'{m}.all.parquet') for m in months]}) where left(od, 7) between '{CFG["start_month"]}' and '{CFG["end_month"]}' group by cn, od")
    con.execute(f"copy (select left(od, 7) open_month, count(*) postings, count(*) filter (mentions_transcript) mention_transcript from a group by 1 order by 1) to '{ROOT}/data/coursework_postings_by_month.csv' (header)")
    flags = ", ".join(f"bool_or(category = '{c}') {c}" for c in CATEGORIES)
    con.execute(f"""copy (select cn control_number, od open_date, any_value(department) department, any_value(agency) agency, any_value(series) series,
        any_value(title) title, {flags}, string_agg(distinct sentence, ' || ' order by sentence) sentences, 'https://www.usajobs.gov/job/' || cn link
        from read_parquet({[str(WORK / f'{m}.flagged.parquet') for m in months]}, union_by_name=true) where left(od, 7) between '{CFG["start_month"]}' and '{CFG["end_month"]}' group by cn, od order by cn, od)
        to '{ROOT}/data/coursework_flagged_postings.parquet' (compression zstd)""")
    print("files", len(files), "postings", con.execute("select count(*) from a").fetchone()[0])
