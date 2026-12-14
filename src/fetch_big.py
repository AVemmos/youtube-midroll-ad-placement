"""Large-scale collection: ~140 channels across 13 genres.

Same record format as fetch.py plus a "genre" field. Resumable: re-running skips videos already saved.
Seeds the output with the original 168 videos (data/videos.jsonl).

Usage: python src/fetch_big.py [per_channel] [workers]
"""
import json, sys, time, random, threading, pathlib
from concurrent.futures import ThreadPoolExecutor, as_completed
import yt_dlp
from fetch import sponsor_segments, MIN_LEN, MAX_LEN

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "videos_big.jsonl"
SMALL = ROOT / "data" / "videos.jsonl"

GENRES = {
    "Science": ["veritasium", "kurzgesagt", "Vsauce", "3blue1brown", "TomScottGo", "CGPGrey", "SciShow", "pbsspacetime",
                "scottmanley", "NileRed", "TechnologyConnections", "SteveMould", "numberphile", "smartereveryday", "AlphaPhoenixChannel"],
    "Tech": ["mkbhd", "LinusTechTips", "Mrwhosetheboss", "unboxtherapy", "Dave2D", "JerryRigEverything", "AustinEvans",
             "ShortCircuit", "GamersNexus", "Hardwareunboxed", "MentalOutlaw", "Fireship", "ThePrimeTimeagen"],
    "Gaming": ["markiplier", "jacksepticeye", "GameTheory", "videogamedunkey", "LudwigAhgren", "penguinz0", "NoclipDocs",
               "JacobGeller", "SkillUp", "Nakeyjakey", "Wolfeyvgc", "PeopleMakeGames"],
    "Entertainment": ["MrBeast", "DudePerfect", "SamandColby", "Sidemen", "GoodMythicalMorning", "FirstWeFeast",
                      "WhistlinDiesel", "airrack", "ryan", "YesTheory", "MarkRober", "BeastReacts"],
    "Vlog & lifestyle": ["caseyneistat", "aliabdaal", "mattdavella", "DrewBinsky", "emmachamberlain", "NathanielDrew",
                         "Lavendaire", "thomasfrank", "WillTennyson", "Kurtis Conner".replace(" ", "")],
    "Food": ["JoshuaWeissman", "babishculinaryuniverse", "EthanChlebowski", "SortedFood", "bonappetit", "JKenjiLopezAlt",
             "AdamRagusea", "MythicalKitchen", "NotAnotherCookingShow", "Internetshaquille"],
    "Finance & business": ["GrahamStephan", "AndreiJikh", "ColdFusion", "EconomicsExplained", "PBoyle", "ThePlainBagel",
                           "HowMoneyWorks", "ModernMBA", "MagnatesMedia", "Coffeezilla", "johnnyharris", "Wendoverproductions"],
    "History & geography": ["OverSimplified", "KingsandGenerals", "HistoriaCivilis", "SimpleHistory", "KnowingBetter",
                            "RealLifeLore", "Geographyking", "Atun-Shei", "TheRedPen", "MrBallen", "PolyMatter", "Vox"],
    "Engineering & making": ["StuffMadeHere", "PracticalEngineeringChannel", "RealEngineering", "integza", "MichaelReeves",
                             "ElectroBOOM", "colinfurze", "ThisOldTony", "tested", "WilliamOsman", "AdamSavagesTested",
                             "Hacksmith", "AgentJayZ"],
    "Video essays": ["PhilosophyTube", "Wisecrack", "Nerdwriter1", "LessonsfromtheScreenplay", "CinemaWins", "InternetHistorian",
                     "Moon-Real", "Sseth", "MediaCrit", "StoryBrain", "PatrickHWillems", "maggiemaesfishtank"],
    "Fitness & health": ["JeffNippard", "athleanx", "RenaissancePeriodization", "JeremyEthier", "MoreplatesMoredates",
                         "GrowWithJo", "DrMike", "ScienceForSport"],
    "Cars": ["DougDeMuro", "DonutMedia", "CleetusMcFarland", "savagegeese", "EngineeringExplained", "HooviesGarage",
             "Throttlehouse", "CarWow"],
    "Music": ["RickBeato", "AdamNeely", "12tone", "DavidBruceComposer", "andrewhuang", "TwoSetViolin", "Jacob Collier".replace(" ", "")],
}

_local = threading.local()
_lock = threading.Lock()


def ydl(flat=False):
    key = "flat" if flat else "full"
    if not hasattr(_local, key):
        opts = {"quiet": True, "no_warnings": True, "skip_download": True}
        if flat:
            opts.update(extract_flat=True, playlistend=90)
        setattr(_local, key, yt_dlp.YoutubeDL(opts))
    return getattr(_local, key)


def list_channel(genre, handle, per_channel):
    try:
        info = ydl(flat=True).extract_info(f"https://www.youtube.com/@{handle}/videos", download=False)
    except Exception as e:
        return genre, handle, None, [], str(e)[:80]
    name = info.get("channel") or info.get("uploader") or handle
    vids = [e["id"] for e in (info.get("entries") or []) if MIN_LEN <= (e.get("duration") or 0) <= MAX_LEN]
    return genre, handle, name, vids[: int(per_channel * 1.3)], None


def fetch_video(vid, genre, channel):
    time.sleep(random.uniform(0.3, 1.2))
    try:
        i = ydl().extract_info(f"https://www.youtube.com/watch?v={vid}", download=False)
    except Exception as e:
        return None, str(e)[:80]
    if not i.get("heatmap"):
        return None, "no heatmap"
    return {
        "id": i["id"], "channel": channel, "genre": genre, "title": i.get("title"), "duration": i.get("duration"),
        "views": i.get("view_count"), "likes": i.get("like_count"), "comments": i.get("comment_count"),
        "category": (i.get("categories") or [None])[0], "upload_date": i.get("upload_date"),
        "heatmap": [[h["start_time"], h["end_time"], h["value"]] for h in i["heatmap"]],
        "chapters": [[c["start_time"], c["end_time"], c.get("title")] for c in (i.get("chapters") or [])],
        "sponsor": sponsor_segments(i["id"]),
    }, None


def main(per_channel=30, workers=6):
    genre_of = {h.lower(): g for g, hs in GENRES.items() for h in hs}
    done = {}
    if OUT.exists():
        for l in OUT.open():
            r = json.loads(l); done[r["id"]] = r
    else:  # seed with the original 168
        with OUT.open("w") as f:
            for l in SMALL.open():
                r = json.loads(l)
                r["genre"] = next((g for g, hs in GENRES.items() for h in hs
                                   if h.lower().replace("-", "") in r["channel"].lower().replace(" ", "")), "Science")
                f.write(json.dumps(r) + "\n"); done[r["id"]] = r
    print(f"starting with {len(done)} videos", flush=True)

    jobs, seen_channels = [], {}
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(list_channel, g, h, per_channel) for g, hs in GENRES.items() for h in hs]
        for fu in as_completed(futs):
            g, h, name, vids, err = fu.result()
            if err:
                print(f"  channel @{h}: skipped ({err})", flush=True); continue
            have = sum(1 for r in done.values() if r["channel"] in (name, h))
            todo = [v for v in vids if v not in done]
            seen_channels[name] = len(vids)
            jobs += [(v, g, name) for v in todo[: max(0, int(per_channel * 1.3) - have)]]
            print(f"  channel {name:32s} [{g}] {len(vids)} eligible, {len(todo)} new", flush=True)
    random.shuffle(jobs)
    print(f"{len(seen_channels)} channels, {len(jobs)} videos to fetch", flush=True)

    ok = fail = 0; t0 = time.time()
    with OUT.open("a") as f, ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(fetch_video, *j) for j in jobs]
        for n, fu in enumerate(as_completed(futs), 1):
            rec, err = fu.result()
            with _lock:
                if rec:
                    f.write(json.dumps(rec) + "\n"); f.flush(); ok += 1
                else:
                    fail += 1
                if n % 50 == 0 or n == len(jobs):
                    el = time.time() - t0
                    print(f"[{n}/{len(jobs)}] saved {ok}, skipped {fail}, {el/60:.1f} min elapsed, "
                          f"~{el/n*(len(jobs)-n)/60:.0f} min left", flush=True)
    print(f"DONE: {len(done) + ok} videos total in {OUT.name}", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 30, int(sys.argv[2]) if len(sys.argv) > 2 else 6)
