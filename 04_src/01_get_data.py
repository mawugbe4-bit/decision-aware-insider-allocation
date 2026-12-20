"""Fetch third-party code and data at run time. Nothing fetched is ever pushed to GitHub.
Commands:
  python 04_src/01_get_data.py --baseline1     clone the decision baseline at its pinned commit
  python 04_src/01_get_data.py --spedia        download SPEDIA and check its MD5
  python 04_src/01_get_data.py --manual        print the steps for CERT and LANL (large files)
Outputs:  files under 02_data/raw/ (blocked by .gitignore)"""
import hashlib
import shutil
import subprocess
import sys
import urllib.request

from common import ROOT, done, load_config, parse_args, say

MANUAL = """
CERT insider threat test dataset (r4.2 and r5.2)
  Source : https://doi.org/10.1184/R1/12841247.v1
  Size   : large. The web logs alone run to tens of GB for each release.
  Before you share any derived file, read license.txt inside the release.
  Then build the user-day file with the transfer baseline's own driver:
    git clone https://github.com/alriyami7777-alt/crossdataset-insider-threat
    (its README gives the stages: build-c2, c2, build-rest, rf)
  Check your counts against its published manifest before any model runs:
    CERT r4.2: 330,452 user-days, 966 positive.  CERT r5.2: 693,649 user-days, 1,307 positive.

LANL Comprehensive, Multi-Source Cyber-Security Events
  Source : https://doi.org/10.17021/1179829   (about 12 GB compressed, licence CC0)

Plan both downloads on a campus connection. Mobile data will be costly.
Save every file under 02_data/raw/ and record it in 02_data/datasheet.md.
"""


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_baseline1(cfg):
    b = cfg["baseline1"]
    target = ROOT / b["local_dir"]
    if not shutil.which("git"):
        sys.exit("Git is not installed. Fix: install Git, then run this command again.")
    if not target.exists():
        say(f"Cloning {b['repo_url']} ...")
        subprocess.run(["git", "clone", b["repo_url"], str(target)], check=True)
    subprocess.run(["git", "-C", str(target), "checkout", "--quiet", b["commit"]], check=True)
    say(f"  decision baseline ready at {b['local_dir']} (commit {b['commit']})")


def get_spedia(cfg):
    d = cfg["downloads"]
    out = ROOT / d["spedia_file"]
    if not out.exists():
        say("Downloading SPEDIA (43 MB) ...")
        try:
            urllib.request.urlretrieve(d["spedia_url"], out)
        except OSError as err:
            sys.exit(f"Download failed: {err}\nFix: check your connection, or download the file by hand "
                     f"from https://doi.org/10.5281/zenodo.15495572 and save it as {d['spedia_file']}.")
    got = md5(out)
    if got != d["spedia_md5"]:
        sys.exit(f"MD5 does not match.\n  expected {d['spedia_md5']}\n  got      {got}\n"
                 "Fix: delete the file and download it again. If it still differs, a newer version "
                 "was served. Record the version and tell your supervisor.")
    say(f"  SPEDIA ready at {d['spedia_file']} (MD5 checked)")


def main():
    def extra(p):
        p.add_argument("--baseline1", action="store_true")
        p.add_argument("--spedia", action="store_true")
        p.add_argument("--manual", action="store_true")
    args = parse_args(__doc__, extra)
    cfg = load_config(args.config)
    if not (args.baseline1 or args.spedia or args.manual):
        say("Nothing chosen. Use --baseline1, --spedia or --manual. The demo needs none of them.")
        return
    if args.baseline1:
        get_baseline1(cfg)
    if args.spedia:
        get_spedia(cfg)
    if args.manual:
        say(MANUAL)
    done("data step finished.", "python 04_src/09_rebuild_baseline1.py   (after --baseline1)")


if __name__ == "__main__":
    main()
