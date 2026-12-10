# Job ads that cite 5 U.S.C. 3115

`scan.py` pulls 2024 USAJobs ads whose text matches the wording of 5 U.S.C. 3115 or 5 CFR 315.614. `summarize.py` keeps the ones
that cite it by name and counts unique announcements. `denominator.py` counts all postings opened in 2024. Outputs are in `out/`.

Checks, kept in `out/`:
- The strict count was re-done with a different regex engine (Python `re` against DuckDB's). The totals agree.
- `miss_check_loose_only.csv` lists every ad that a looser pattern matched and the strict one did not, with the text around the
  match and what it turned out to be. None was a citation of this statute.

This counts ads that name the authority. An ad that uses it without naming it is not counted.
