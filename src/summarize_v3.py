"""Summarise data/v3: per-channel and per-genre counts and coverage, skip reasons, transcript coverage.

Writes data/v3/summary.csv (one row per channel, plus per-genre rows and a TOTAL row, marked by "level"),
data/v3/channels.csv (channel table incl. latest subscriber count, which also covers seeded videos_big records
that predate the subscribers field), data/v3/skip_reasons.csv, and prints a markdown digest.

Usage: python src/summarize_v3.py
"""
import json, sys, pathlib, collections, csv, statistics

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fetch_v3 as F  # noqa: E402


def main():
    vids = F.load_jsonl(F.OUT)
    chans = {}
    for c in F.load_jsonl(F.CHANNELS):
        if not c.get("error"):
            chans[c["handle"].lower()] = c
    idx = {}
    for r in F.load_jsonl(F.TR_INDEX):
        idx[r["id"]] = r
    tr = {p.stem for p in F.TR_DIR.glob("*.json")}
    skips = F.load_jsonl(F.SKIPS)

    subs = {}
    for v in vids:
        if v.get("subscribers"):
            subs[v["channel"]] = max(subs.get(v["channel"], 0), v["subscribers"])

    def agg(rows):
        n = len(rows)
        ups = sorted(r["upload_date"] for r in rows if r.get("upload_date"))
        col = sorted({r.get("collected_at") or "pre-v3 (videos_big)" for r in rows})
        return {
            "videos": n,
            "with_heatmap": sum(bool(r.get("heatmap")) for r in rows),
            "with_chapters": sum(bool(r.get("chapters")) for r in rows),
            "with_sponsor": sum(bool(r.get("sponsor")) for r in rows),
            "with_sponsor_and_chapters": sum(bool(r.get("sponsor")) and bool(r.get("chapters")) for r in rows),
            "with_transcript": sum(r["id"] in tr for r in rows),
            "transcript_manual": sum(idx.get(r["id"], {}).get("kind") == "manual" for r in rows),
            "transcript_auto": sum(idx.get(r["id"], {}).get("kind") == "auto" for r in rows),
            "with_subscribers_field": sum(r.get("subscribers") is not None for r in rows),
            "median_duration_min": round(statistics.median(r["duration"] for r in rows) / 60, 1) if n else None,
            "median_views": int(statistics.median(r["views"] for r in rows if r.get("views") is not None)) if n else None,
            "first_upload": ups[0] if ups else "", "last_upload": ups[-1] if ups else "",
            "collected": ";".join(col),
        }

    by_ch = collections.defaultdict(list); by_g = collections.defaultdict(list)
    for v in vids:
        by_ch[(v.get("genre"), v["channel"])].append(v); by_g[v.get("genre")].append(v)

    rows = []
    for (g, ch), rs in sorted(by_ch.items(), key=lambda kv: (kv[0][0] or "", -len(kv[1]))):
        rows.append({"level": "channel", "genre": g, "channel": ch, "subscribers": subs.get(ch, ""), **agg(rs)})
    for g, rs in sorted(by_g.items(), key=lambda kv: -len(kv[1])):
        rows.append({"level": "genre", "genre": g, "channel": f"{len({r['channel'] for r in rs})} channels",
                     "subscribers": "", **agg(rs)})
    rows.append({"level": "total", "genre": f"{len(by_g)} genres", "channel": f"{len(by_ch)} channels",
                 "subscribers": "", **agg(vids)})
    with (F.V3 / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # channel table
    with (F.V3 / "channels.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["handle", "channel", "genre", "channel_id", "subscribers_latest",
                                       "eligible_listed", "videos_saved", "listed_at"])
        cnt = collections.Counter(v["channel"] for v in vids)
        for h, c in sorted(chans.items(), key=lambda kv: (kv[1]["genre"], kv[0])):
            w.writerow([c["handle"], c["name"], c["genre"], c.get("channel_id"), subs.get(c["name"], ""),
                        len(c["eligible"]), cnt.get(c["name"], 0), c["listed_at"]])

    reasons = collections.Counter(s["reason"] if not s["reason"].startswith("error") else "other error" for s in skips)
    failed_channels = {}
    for c in F.load_jsonl(F.CHANNELS):
        if c.get("error") and c["handle"].lower() not in chans:
            failed_channels[c["handle"]] = c["error"]
    with (F.V3 / "skip_reasons.csv").open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["kind", "reason_or_handle", "count_or_error"])
        for r, n in reasons.most_common():
            w.writerow(["video_skip", r, n])
        for h, e in sorted(failed_channels.items()):
            w.writerow(["channel_failed", h, e])

    tot = rows[-1]
    print(f"## Totals\n\n{tot['videos']} videos, {len(by_ch)} channels, {len(by_g)} genres; heatmap {tot['with_heatmap']}, "
          f"chapters {tot['with_chapters']}, sponsor {tot['with_sponsor']}, sponsor+chapters {tot['with_sponsor_and_chapters']}, "
          f"transcripts {tot['with_transcript']} (manual {tot['transcript_manual']}, auto {tot['transcript_auto']}); "
          f"transcript files on disk {len(tr)}\n")
    print("## By genre\n\n| genre | channels | videos | chapters | sponsor | transcripts | median min |\n|---|---|---|---|---|---|---|")
    for r in rows:
        if r["level"] == "genre":
            print(f"| {r['genre']} | {r['channel'].split()[0]} | {r['videos']} | {r['with_chapters']} | {r['with_sponsor']} | "
                  f"{r['with_transcript']} | {r['median_duration_min']} |")
    print("\n## Video skip reasons (this collection)\n")
    for r, n in reasons.most_common():
        print(f"- {r}: {n}")
    print(f"\n## Channels that could not be listed ({len(failed_channels)})\n")
    for h, e in sorted(failed_channels.items()):
        print(f"- @{h}: {e[e.find(':', 20)+1:][:70].strip() if ':' in e else e[:70]}")


if __name__ == "__main__":
    main()
