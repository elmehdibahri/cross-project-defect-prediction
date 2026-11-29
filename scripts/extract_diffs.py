"""Extract commit messages and code changes for every ApacheJIT commit.

Usage: python3 -I extract_diffs.py <apachejit_total.csv> <repos_dir> <out_dir>
Writes one parquet per project into out_dir.
"""
import json
import os
import subprocess
import sys

import pandas as pd

MAX_LINE_CHARS = 500      # very long lines (minified/generated) are cut
MAX_LINES_PER_COMMIT = 5000  # huge commits are truncated and flagged

csv_path, repos_dir, out_dir = sys.argv[1:4]
os.makedirs(out_dir, exist_ok=True)
df = pd.read_csv(csv_path)

# Repos to search for each project's commits, in order (split Hadoop repos fall back to the main one)
REPOS = {p: [p.split("/")[1]] for p in df.project.unique()}
REPOS["apache/hadoop-hdfs"] = ["hadoop-hdfs", "hadoop"]
REPOS["apache/hadoop-mapreduce"] = ["hadoop-mapreduce", "hadoop"]

SEP = "\x1e@@COMMIT@@"


def existing(repo, hashes):
    """Return the subset of hashes that exist as commits in repo."""
    p = subprocess.run(["git", "-C", repo, "cat-file", "--batch-check"],
                       input="\n".join(hashes) + "\n", capture_output=True, text=True)
    return {line.split()[0] for line in p.stdout.splitlines() if line.endswith(" commit") or " commit " in line}


def parse_stream(text):
    rows = {}
    for chunk in text.split(SEP)[1:]:
        header, _, rest = chunk.partition("\x1f")
        sha = header.strip()
        msg, _, patch = rest.partition("\x1d")
        files, cur, total, truncated = [], None, 0, False
        for line in patch.splitlines():
            if line.startswith("diff --git "):
                cur = {"file": line.split(" b/", 1)[-1], "added": [], "deleted": []}
                files.append(cur)
            elif cur is None or line.startswith(("+++", "---", "@@", "index ", "new file", "deleted file",
                                                  "similarity", "rename ", "old mode", "new mode", "Binary files")):
                if cur is not None and line.startswith("Binary files"):
                    cur["binary"] = True
                continue
            elif line[:1] in "+-":
                if total >= MAX_LINES_PER_COMMIT:
                    truncated = True
                    continue
                code = line[1:][:MAX_LINE_CHARS]
                if code.strip():
                    cur["added" if line[0] == "+" else "deleted"].append(code)
                    total += 1
        rows[sha] = {
            "commit_message": msg.strip(),
            "changes": json.dumps(files, ensure_ascii=False),
            "n_files_in_diff": len(files),
            "n_changed_lines_kept": total,
            "truncated": truncated,
        }
    return rows


summary = []
for project, group in df.groupby("project"):
    out_file = os.path.join(out_dir, project.split("/")[1] + ".parquet")
    if os.path.exists(out_file):
        print("skip", project, flush=True)
        continue
    todo = set(group.commit_id)
    found = {}
    for name in REPOS[project]:
        repo = os.path.join(repos_dir, name + ".git")
        if not os.path.isdir(repo) or not todo:
            continue
        present = existing(repo, sorted(todo))
        hashes = sorted(present)
        for i in range(0, len(hashes), 2000):
            batch = hashes[i:i + 2000]
            p = subprocess.run(
                ["git", "-C", repo, "log", "--no-walk=unsorted", "--stdin", "-p", "-U0", "--no-color",
                 "--no-ext-diff", f"--format={SEP}%H\x1f%B\x1d"],
                input="\n".join(batch) + "\n", capture_output=True, text=True, errors="replace")
            found.update(parse_stream(p.stdout))
        todo -= set(found)
    out = group.copy()
    extra = pd.DataFrame.from_dict(found, orient="index")
    out = out.merge(extra, left_on="commit_id", right_index=True, how="left")
    out["code_available"] = out.commit_message.notna()
    out.to_parquet(out_file, index=False)
    summary.append((project, len(group), int(out.code_available.sum())))
    print(f"{project}: {out.code_available.sum()}/{len(group)} commits with code", flush=True)

print("SUMMARY", summary)
