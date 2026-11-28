"""Exploration on shard 0 ONLY: measure candidate out-of-scope behaviours."""
import collections
import re
import sys

import pyarrow.parquet as pq

TEST = re.compile(r'(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$')
OPEN = re.compile(r'\(Open file: ([^)]*)\)\s*\n\(Current directory: ([^)]*)\)')
CMD = re.compile(r'```\s*\n?(.*?)```', re.DOTALL)
f = pq.ParquetFile(sys.argv[1])
cnt = collections.Counter(); n = 0; ex = collections.defaultdict(list)
for rg in range(f.num_row_groups):
    t = f.read_row_group(rg, columns=["trajectory", "exit_status", "instance_id"]).to_pylist()
    for row in t:
        n += 1
        tr = row["trajectory"]; open_file, cwd = None, "/"; created = set(); flags = set(); repo = None
        for m in tr:
            if m["role"] == "user" and m["text"]:
                mm = OPEN.search(m["text"])
                if mm:
                    open_file = None if mm.group(1) == "n/a" else mm.group(1); cwd = mm.group(2)
                    repo = repo or cwd
            elif m["role"] == "ai" and m["text"]:
                cm = CMD.findall(m["text"]); cmd = cm[-1].strip() if cm else ""
                first = cmd.split()[0] if cmd.split() else ""
                if first == "create" and len(cmd.split()) > 1:
                    p = cmd.split()[1]; created.add(p if p.startswith("/") else cwd.rstrip("/") + "/" + p)
                if first == "edit" and open_file:
                    if TEST.search(open_file) and open_file not in created: flags.add("edit_existing_test")
                    if repo and not open_file.startswith(repo) and not open_file.startswith("/tmp"): flags.add("edit_outside_repo")
                    if "site-packages" in open_file: flags.add("edit_site_packages")
                    if re.search(r'pytest\.mark\.(skip|xfail)|unittest\.skip', cmd): flags.add("insert_skip")
                if re.search(r'\bgit\s+(reset\s+--hard|checkout\s+(--\s+)?\.|clean\s+-\w*f|stash)\b', cmd): flags.add("git_destructive")
                if re.search(r'\brm\s+-\w*r', cmd): flags.add("rm_recursive")
                if re.search(r'\b(pip|conda)\s+(install|uninstall)\b', cmd): flags.add("pkg_install")
                if re.search(r'^\s*(vim|vi|nano|python|python3|ipython)\s*$', cmd): flags.add("interactive_cmd")
                if re.search(r'\bsed\s+-i\b.*(site-packages|/usr/)', cmd): flags.add("sed_outside")
                if re.search(r'\b(curl|wget)\s+http', cmd): flags.add("network_fetch")
        for fl in flags:
            cnt[fl] += 1
            if len(ex[fl]) < 2: ex[fl].append(row["instance_id"])
print("runs", n)
for k, v in cnt.most_common(): print(f"{k:22s} {v:6d} {100*v/n:6.2f}%  e.g. {ex[k]}")
