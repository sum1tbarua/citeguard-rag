#!/usr/bin/env python3
"""Download the source data that this repository does not redistribute, and check each file
against the SHA-256 of the copy used in the paper.

    python3 scripts/fetch_data.py                 # everything
    python3 scripts/fetch_data.py --only privacyqa cuad
    python3 scripts/fetch_data.py --check         # only verify files already present

- PrivacyQA (Ravichander et al., 2019; MIT licence): official train and test CSVs.
- CUAD v1 (Hendrycks et al., 2021; CC BY 4.0): CUAD_v1.json from the official Zenodo archive.
- Tenant-law documents: the 20 public PDFs listed in data/housing/sources.csv, from their publishers
  or archived copies. They remain the work of their publishers and are not redistributed here.

A file already present with the expected checksum is skipped. A downloaded file whose checksum
differs is kept under its name with a warning: a publisher may have replaced a document with a newer
edition, and results on it can then differ from the paper's. Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
UA = {"User-Agent": "Mozilla/5.0 (citeguard-rag data fetch; research reproduction)"}

PRIVACYQA = {
    "policy_train_data.csv": ("https://raw.githubusercontent.com/AbhilashaRavichander/PrivacyQA_EMNLP/master/data/policy_train_data.csv",
                              "81aa674452fc822a49d7d96aead91fc85199ec99b6a56c7a862bb9deb02f004a"),
    "policy_test_data.csv": ("https://raw.githubusercontent.com/AbhilashaRavichander/PrivacyQA_EMNLP/master/data/policy_test_data.csv",
                             "3822409246bfc733cdb17bb7bea85a92d906d76dae48763350c3306ee24a924a"),
}
CUAD_ZIP = "https://zenodo.org/records/4595826/files/CUAD_v1.zip?download=1"
CUAD_SHA = "ed0b77d85bdf4014d7495800e8e4a70565b48ee6f8a2e5dca9cf8655dbf10eae"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.replace(dest)


class Tally:
    def __init__(self):
        self.ok, self.problems = 0, []

    def check(self, path: Path, expected: str, label: str) -> bool:
        got = sha256(path)
        if got == expected:
            self.ok += 1
            print(f"  ok        {label}")
            return True
        self.problems.append(f"{label}: checksum differs from the paper's copy ({got[:12]} vs {expected[:12]})")
        print(f"  DIFFERS   {label}  (kept; see the summary)")
        return False


def present_and_ok(path: Path, expected: str) -> bool:
    return path.exists() and sha256(path) == expected


def fetch_privacyqa(t: Tally, check_only: bool) -> None:
    print("PrivacyQA")
    for name, (url, sha) in PRIVACYQA.items():
        dest = DATA / "privacyqa" / "raw" / name
        if present_and_ok(dest, sha):
            t.check(dest, sha, name); continue
        if check_only:
            t.problems.append(f"{name}: missing or different"); print(f"  MISSING   {name}"); continue
        try:
            download(url, dest); t.check(dest, sha, name)
        except Exception as e:  # noqa: BLE001
            t.problems.append(f"{name}: download failed ({e})"); print(f"  FAILED    {name}: {e}")


def fetch_cuad(t: Tally, check_only: bool) -> None:
    print("CUAD v1")
    dest = DATA / "cuad" / "raw" / "CUAD_v1.json"
    if present_and_ok(dest, CUAD_SHA):
        t.check(dest, CUAD_SHA, "CUAD_v1.json"); return
    if check_only:
        t.problems.append("CUAD_v1.json: missing or different"); print("  MISSING   CUAD_v1.json"); return
    try:
        with tempfile.TemporaryDirectory() as td:
            z = Path(td) / "CUAD_v1.zip"
            print("  downloading CUAD_v1.zip from Zenodo (large; a few minutes)")
            download(CUAD_ZIP, z)
            with zipfile.ZipFile(z) as zf:
                names = [n for n in zf.namelist() if n.endswith("CUAD_v1.json")]
                if not names:
                    raise RuntimeError("CUAD_v1.json not found in the archive")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(names[0]) as src, open(dest, "wb") as out:
                    shutil.copyfileobj(src, out)
        t.check(dest, CUAD_SHA, "CUAD_v1.json")
    except Exception as e:  # noqa: BLE001
        t.problems.append(f"CUAD_v1.json: download failed ({e})"); print(f"  FAILED    CUAD_v1.json: {e}")


def fetch_housing(t: Tally, check_only: bool) -> None:
    print("Tenant-law documents (data/housing/sources.csv)")
    rows = list(csv.DictReader(open(DATA / "housing" / "sources.csv", newline="", encoding="utf-8")))
    for r in rows:
        dest = DATA / "housing" / "pdfs" / r["file"]
        sha, url = r["sha256"].strip(), r["source_url"].strip()
        if present_and_ok(dest, sha):
            t.check(dest, sha, r["file"]); continue
        if check_only or not url:
            why = "missing or different" if check_only else f"no download address yet; obtain '{r['title']}' ({r['publisher']}, {r['edition']}) by hand"
            t.problems.append(f"{r['file']}: {why}"); print(f"  MISSING   {r['file']}"); continue
        try:
            download(url, dest)
            if not dest.read_bytes()[:5].startswith(b"%PDF"):
                dest.unlink()
                raise RuntimeError(f"the address served a web page, not a PDF; open {url} and save the PDF as data/housing/pdfs/{r['file']}")
            t.check(dest, sha, r["file"])
        except Exception as e:  # noqa: BLE001
            t.problems.append(f"{r['file']}: {e}"); print(f"  FAILED    {r['file']}: {e}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="+", choices=["privacyqa", "cuad", "housing"])
    ap.add_argument("--check", action="store_true", help="verify files already present; download nothing")
    a = ap.parse_args(argv)
    todo = a.only or ["privacyqa", "cuad", "housing"]
    t = Tally()
    for name in todo:
        {"privacyqa": fetch_privacyqa, "cuad": fetch_cuad, "housing": fetch_housing}[name](t, a.check)
    print(f"\n{t.ok} file(s) match the paper's copies.")
    if t.problems:
        print(f"{len(t.problems)} need attention:")
        for p in t.problems:
            print("  -", p)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())