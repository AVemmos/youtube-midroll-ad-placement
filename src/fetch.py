"""Collect real engagement data for long-form YouTube videos.

For each video we keep:
  - duration, views, category, channel
  - the public "most replayed" heatmap (100 points, normalized 0..1): our proxy for viewer interest over time
  - chapters (natural break points chosen by the creator)
  - SponsorBlock sponsor segments: where the creator actually placed in-video ads (crowdsourced, public)

Usage: python src/fetch.py [per_channel]
"""
import json, sys, time, pathlib, requests, yt_dlp

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "videos.jsonl"

CHANNELS = {
    "Veritasium": "https://www.youtube.com/@veritasium/videos",
    "Mark Rober": "https://www.youtube.com/@MarkRober/videos",
    "MKBHD": "https://www.youtube.com/@mkbhd/videos",
    "Linus Tech Tips": "https://www.youtube.com/@LinusTechTips/videos",
    "Johnny Harris": "https://www.youtube.com/@johnnyharris/videos",
    "Wendover Productions": "https://www.youtube.com/@Wendoverproductions/videos",
    "Real Engineering": "https://www.youtube.com/@RealEngineering/videos",
    "Mrwhosetheboss": "https://www.youtube.com/@Mrwhosetheboss/videos",
    "Ali Abdaal": "https://www.youtube.com/@aliabdaal/videos",
    "Yes Theory": "https://www.youtube.com/@YesTheory/videos",
    "Smarter Every Day": "https://www.youtube.com/@smartereveryday/videos",
    "Stuff Made Here": "https://www.youtube.com/@StuffMadeHere/videos",
    "Mental Outlaw": "https://www.youtube.com/@MentalOutlaw/videos",
    "Practical Engineering": "https://www.youtube.com/@PracticalEngineeringChannel/videos",
}
MIN_LEN, MAX_LEN = 8 * 60, 60 * 60   # mid-rolls are only allowed on videos of 8+ minutes


def sponsor_segments(vid):
    try:
        r = requests.get("https://sponsor.ajay.app/api/skipSegments",
                         params={"videoID": vid, "categories": json.dumps(["sponsor", "selfpromo"])}, timeout=15)
        if r.status_code != 200:
            return []
        return [{"start": s["segment"][0], "end": s["segment"][1], "category": s["category"]} for s in r.json()]
    except Exception:
        return []


def main(per_channel=12):
    OUT.parent.mkdir(exist_ok=True)
    done = set()
    if OUT.exists():
        done = {json.loads(l)["id"] for l in OUT.open()}
    flat = yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "extract_flat": True, "playlistend": per_channel * 3})
    full = yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True})
    with OUT.open("a") as f:
        for ch, url in CHANNELS.items():
            try:
                entries = flat.extract_info(url, download=False).get("entries") or []
            except Exception as e:
                print("skip channel", ch, e); continue
            kept = 0
            for e in entries:
                if kept >= per_channel:
                    break
                d = e.get("duration") or 0
                if not (MIN_LEN <= d <= MAX_LEN) or e["id"] in done:
                    continue
                try:
                    i = full.extract_info(f"https://www.youtube.com/watch?v={e['id']}", download=False)
                except Exception as ex:
                    print("skip video", e["id"], ex); continue
                if not i.get("heatmap"):
                    continue
                rec = {
                    "id": i["id"], "channel": ch, "title": i.get("title"), "duration": i.get("duration"),
                    "views": i.get("view_count"), "likes": i.get("like_count"),
                    "category": (i.get("categories") or [None])[0], "upload_date": i.get("upload_date"),
                    "heatmap": [[h["start_time"], h["end_time"], h["value"]] for h in i["heatmap"]],
                    "chapters": [[c["start_time"], c["end_time"], c.get("title")] for c in (i.get("chapters") or [])],
                    "sponsor": sponsor_segments(i["id"]),
                }
                f.write(json.dumps(rec) + "\n"); f.flush()
                kept += 1
                print(f"{ch:22s} {rec['duration']//60:3d} min  chapters={len(rec['chapters']):2d} sponsor={len(rec['sponsor'])}  {rec['title'][:50]}")
                time.sleep(1.0)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
