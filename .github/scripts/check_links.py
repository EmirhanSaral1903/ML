"""README'lerdeki yerel bağlantıları, görselleri ve #çapaları denetler. Kırık varsa çıkış kodu 1."""
import glob
import os
import re
import sys


def slug(h):
    h = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", h)
    return re.sub(r"[^\w\- ]", "", re.sub(r"[`*]", "", h).strip().lower()).replace(" ", "-")


def prose(p):
    return re.sub(r"```.*?```", "", open(p, encoding="utf-8").read(), flags=re.S)


def anchors(p):
    return {slug(line.lstrip("#")) for line in prose(p).splitlines() if re.match(r"#{1,6} ", line)}


bad = 0
for p in sorted(glob.glob("**/*.md", recursive=True)):
    for m in re.findall(r"\]\(([^)\s]+)\)|src=\"([^\"]+)\"", prose(p)):
        link = m[0] or m[1]
        if re.match(r"https?:|mailto:", link):
            continue
        f, _, a = link.partition("#")
        q = os.path.normpath(os.path.join(os.path.dirname(p), f)) if f else p
        if not os.path.exists(q) or (a and q.endswith(".md") and a not in anchors(q)):
            print(f"KIRIK  {p}: {link}"); bad += 1
print(f"{bad} kırık bağlantı")
sys.exit(bool(bad))
