#!/usr/bin/env python3
"""Download the ESMI files (Prayas, Harvard Dataverse doi:10.7910/DVN/CLLZZM) to data/raw/esmi/.

Run on YOUR machine:  python scripts/download_esmi.py --only location   (56 KB test first)
                      python scripts/download_esmi.py                   (all 14 files, about 2.4 GB)
Resumes partial files. Uses the Dataverse access API with gbrecs=true, which logs the download in the
dataset's guestbook (Dataverse API docs). Alternatively use the Download button on the dataset page and
fill in the guestbook there, then put the files in data/raw/esmi/.
"""
import argparse
import os
import sys
import urllib.request

BASE = "https://dataverse.harvard.edu/api/access/datafile/{id}?gbrecs=true"
FILES = [  # (id, filename, bytes) from the Dataverse API listing, 9 Nov 2026
    (3360847, "About the initiative.pdf", 644407),
    (3360848, "ESMI location information.tab", 56731),
    (3360846, "ESMI minute-wise voltage data 2014.tab", 15311456),
    (3360855, "ESMI minute-wise voltage data 2015.tab", 205062222),
    (3360857, "ESMI minute-wise voltage data 2016 Jan-June.tab", 208964288),
    (3360856, "ESMI minute-wise voltage data 2016 July-Dec.tab", 235647532),
    (3360888, "ESMI minute-wise voltage data 2017 Jan-April.tab", 187685638),
    (3362275, "ESMI minute-wise voltage data 2017 May-Aug.tab", 181410105),
    (3362278, "ESMI minute-wise voltage data 2017 Sept-Dec.tab", 168156428),
    (3362468, "ESMI minute-wise voltage data 2018 Jan-May.tab", 232186851),
    (3362279, "ESMI minute-wise voltage data 2018 June-Aug.tab", 141815974),
    (3362276, "ESMI minute-wise voltage data 2018 Sep-Dec.tab", 180982884),
    (4411478, "ESMI voltage data 2019 Jan-June.csv", 241193056),
    (4411477, "ESMI voltage data 2019 July-Dec.csv", 186876236),
]


def fetch(fid, name, size, out):
    path = os.path.join(out, name)
    have = os.path.getsize(path) if os.path.exists(path) else 0
    if have >= size * 0.99:        # Dataverse .tab sizes can differ slightly from the listing
        print(f"skip  {name}")
        return
    req = urllib.request.Request(BASE.format(id=fid))
    if have:
        req.add_header("Range", f"bytes={have}-")
    with urllib.request.urlopen(req, timeout=120) as r, open(path, "ab" if have else "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
            print(f"\r{name}: {os.path.getsize(path) / 1e6:.0f} MB", end="")
    print()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/esmi")
    ap.add_argument("--only", help="substring of the file name, e.g. location or 2014")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for fid, name, size in FILES:
        if a.only is None or a.only.lower() in name.lower():
            try:
                fetch(fid, name, size, a.out)
            except Exception as e:
                sys.exit(f"FAILED {name}: {e}\nUse the Download button on https://doi.org/10.7910/DVN/CLLZZM instead.")
