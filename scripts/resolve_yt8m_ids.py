"""Map YouTube-8M pseudo-ids (ViTT `id`) to YouTube video ids.

Uses the public lookup described at
http://research.google.com/youtube8m/video_id_conversion.html :
  GET http://data.yt8m.org/2/j/i/<first 2 chars>/<id>.js  ->  i("<id>","<youtube_id>");
Unresolvable ids (removed videos) are written with an empty value.

  python scripts/resolve_yt8m_ids.py --ids ~/data/vitt/test_id.txt --out ~/data/vitt/test_yt.json
"""
import argparse
import json
import re
import time
import urllib.request


def resolve(yt8m_id: str, timeout: float = 10.0) -> str | None:
    url = f"http://data.yt8m.org/2/j/i/{yt8m_id[:2]}/{yt8m_id}.js"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            m = re.search(r'i\("[^"]+","([^"]+)"\)', r.read().decode())
            return m.group(1) if m else None
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sleep", type=float, default=0.05)
    a = ap.parse_args()
    ids = [x.strip() for x in open(a.ids) if x.strip()]
    out = {}
    for i, k in enumerate(ids):
        out[k] = resolve(k) or ""
        time.sleep(a.sleep)
        if i % 100 == 0:
            print(i, len(ids))
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"resolved {sum(bool(v) for v in out.values())}/{len(out)}")


if __name__ == "__main__":
    main()
