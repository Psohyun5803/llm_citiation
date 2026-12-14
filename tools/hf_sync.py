"""Move the files git does not carry (npz, generations, judge caches, raw data, logs) via a Hugging Face dataset repo.

What goes to HF = every file git ignores (`git ls-files --others --ignored --exclude-standard`), minus
venv/, .env, __pycache__/*.pyc, and (unless --with-internals) results/full/internals_{train,test}/ (17 GB of
residual-stream dumps from the v3 stage, regenerable and not used by v4).

  venv/bin/python tools/hf_sync.py manifest                       # list files -> hf_manifest.tsv (tracked in git)
  venv/bin/python tools/hf_sync.py upload   --repo <user>/llm-citation-artifacts [--with-internals]
  venv/bin/python tools/hf_sync.py download --repo <user>/llm-citation-artifacts   # on the new server, after git clone

Token: HF_WRITE_TOKEN from ./.env if present (read in-process, never printed), else the `huggingface-cli login` token.
The repo is created as a PRIVATE dataset repo. Upload/download are resumable (rerun the same command).
"""
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "hf_manifest.tsv"
EXCLUDE_PREFIX = ("venv/", ".env", ".venv/", ".cache/", "logs_hf_upload.txt")
INTERNALS = ("results/full/internals_train/", "results/full/internals_test/")


def env_token():
    p = ROOT / ".env"
    if p.exists():
        for line in open(p):
            if "=" in line:
                n, v = line.split("=", 1)
                if n.strip().removeprefix("export ").strip() == "HF_WRITE_TOKEN":
                    return v.strip().strip('"').strip("'")
    return None


def files(with_internals):
    out = subprocess.run(["git", "ls-files", "--others", "--ignored", "--exclude-standard", "-z"],
                         cwd=ROOT, capture_output=True, check=True).stdout.decode().split("\0")
    keep = []
    for p in out:
        if not p or p.startswith(EXCLUDE_PREFIX) or "__pycache__/" in p or p.endswith(".pyc"):
            continue
        if not with_internals and p.startswith(INTERNALS):
            continue
        if (ROOT / p).is_file():
            keep.append(p)
    return sorted(keep)


def manifest(with_internals):
    fs = files(with_internals)
    tot = 0
    with open(MANIFEST, "w") as f:
        f.write("path\tbytes\n")
        for p in fs:
            n = (ROOT / p).stat().st_size
            tot += n
            f.write(f"{p}\t{n}\n")
    print(f"{len(fs)} files, {tot / 1e9:.2f} GB -> {MANIFEST.name}")
    return fs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["manifest", "upload", "download"])
    ap.add_argument("--repo")
    ap.add_argument("--with-internals", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    if a.cmd == "manifest":
        manifest(a.with_internals)
        return
    assert a.repo, "--repo <user>/<name> is required"
    from huggingface_hub import HfApi, snapshot_download
    if a.cmd == "upload":
        fs = manifest(a.with_internals)
        api = HfApi(token=env_token())
        api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_large_folder(repo_id=a.repo, repo_type="dataset", folder_path=str(ROOT),
                                allow_patterns=fs + ["hf_manifest.tsv"], num_workers=a.workers)
        print("uploaded", len(fs), "files to", a.repo)
    else:
        snapshot_download(repo_id=a.repo, repo_type="dataset", local_dir=str(ROOT), max_workers=a.workers,
                          token=env_token())
        # check against the manifest that came with git
        miss = [l.split("\t")[0] for l in open(MANIFEST).read().splitlines()[1:]
                if not (ROOT / l.split("\t")[0]).is_file()]
        print("download done;", "all manifest files present" if not miss else f"{len(miss)} missing, e.g. {miss[:5]}")


if __name__ == "__main__":
    main()
