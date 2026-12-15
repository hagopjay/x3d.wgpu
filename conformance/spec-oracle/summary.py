"""Sort a spec_oracle.py run into: models checked clean, models with differences
(split into rules that differ on events or values, and rules that fail only because
the runner reports no stored or initial value), and models the runner cannot drive yet."""
import collections
import re
import sys

clean, differs, blocked, skipped = [], {}, collections.Counter(), []
model = rule = None
rules = collections.defaultdict(dict)
for line in open(sys.argv[1]):
    if m := re.match(r"(ok|FAIL)\s+(\w+): (\d+) (predictions|mesh values) checked.*?(\d+) of (\d+) cases differ", line):
        model = m.group(2)
        if m.group(1) == "ok" and int(m.group(3)) > 0:
            clean.append(model)
        elif m.group(1) == "FAIL":
            differs[model] = int(m.group(3))
        continue
    if m := re.match(r"FAIL (\w+) seed \d+: the runner exited \d+: (.*)", line):
        blocked[(m.group(1), re.sub(r'"[^"]*"|line \d+', "…", m.group(2))[:70])] += 1
        continue
    if m := re.match(r"skip (\w+): (.*)", line):
        skipped.append(m.group(1))
        continue
    if m := re.match(r"\s{5}\[([\w-]+)\]", line):
        rule = m.group(1)
        rules[model].setdefault(rule, set())
        continue
    if m := re.match(r"\s{7}\S+ (event|initial|stored)\b.*, got (.*)  \[", line):
        rules[model][rule].add("unread" if m.group(2) == "None" else m.group(1))

print(f"\nclean ({len(clean)}): {', '.join(clean)}")
print(f"\nwith differences ({len(differs)}):")
for mo in differs:
    real = sorted(r for r, k in rules[mo].items() if k - {"unread"})
    gap = sorted(r for r, k in rules[mo].items() if k == {"unread"})
    print(f"  {mo}: differs [{', '.join(real)}]" + (f"; unread only [{', '.join(gap)}]" if gap else ""))
print(f"\nnot driven yet ({len({m for m, _ in blocked})}):")
for (mo, why), n in sorted(blocked.items()):
    print(f"  {mo}: {why}")
if skipped:
    print(f"\nskipped, no physics backend: {', '.join(skipped)}")
