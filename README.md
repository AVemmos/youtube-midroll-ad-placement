# Where should YouTube mid-roll ads go?

**IEOR 240 (Optimization), UC Berkeley, Fall 2026 · Final project**
Shivam Bhatt · Anastasios Vemmos · Benito Jimenez Jaso · Laura Nungo Pinzon · Daniel Nachum · Eloy Bonniol

Creators who turn on mid-roll ads choose where in a video the ads play. Each ad earns a view from everyone still watching, but some viewers leave, and then they miss later ads and the rest of the video. We model this as an optimization problem, solve it exactly, and test it on 7,500 public YouTube videos from 214 channels.

| | |
|---|---|
| Report | [`deliverables/IEOR240_report.pdf`](deliverables/IEOR240_report.pdf) |
| Slides | [`slides/IEOR240_slides.pdf`](slides/IEOR240_slides.pdf) |
| Video (9:25) | [`video/IEOR240_presentation.mp4`](video/IEOR240_presentation.mp4) |

![Impression uplift of the optimal plan over one ad every 4 minutes](docs/headline.png)

## Main results

All simulated results use assumed viewer-response parameters; real-data results use no viewer model.

- **Exact and fast.** A dynamic program over (slot of the last ad, ads left) solves each video exactly in milliseconds. An equivalent flow-with-gains LP matched it on all 168 test videos and gives a bound within about 1% when watch time is capped, against about 30% for the integer program's relaxation.
- **About 11% more impressions at the same number of ads** than one ad every 4 minutes (10.8%, 95% CI [10.2, 11.6], in simulation). We make no claim about watch time: its sign depends on the viewer assumption.
- **Good heuristics are nearly optimal.** Greedy and local search capture over 99% of the achievable gain; every 4 minutes captures about 84%.
- **Real data:** viewers skip sponsor reads. The replay heatmap jumps by about 0.29 right after a read (2,140 reads, 152 channels, placebo-controlled). Public data could not confirm the cliffhanger or chapter effects that content-based rules rely on.
- **Uncertainty:** with 50 viewer scenarios per video, the stochastic plan beats planning for average parameters by only 0.05 points of the achievable gain.

## Methods

| Method | Where |
|---|---|
| Integer program with McCormick linearization, LP relaxation, branch and bound (HiGHS) | `src/model.py` |
| Dynamic program | `src/model.py` |
| Flow-with-gains LP, Lagrangian bound and path ranking | `src/ext_flow*.py` |
| Benchmark against rules of thumb at scale, channel-clustered bootstrap CIs | `src/ext_scale*.py` |
| Stochastic (SAA), robust and scenario branch and bound; VSS and EVPI | `src/ext_stoch*.py` |
| Real-data checks: placement regimes, discrete-choice fits, placebo tests | `src/ext_calib*.py` |

Method write-ups are in `notes/`, and `EXPANSION.md` summarizes the extension work.

## Running it

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/experiments.py bench      # original 168-video experiments
```

`data/` holds the original 168-video dataset. The 11,890-video v3 snapshot is not included because of its size; `src/fetch_v3.py` rebuilds it from public sources: YouTube's "most replayed" heatmap and chapters (via yt-dlp) and SponsorBlock segments. No login or cookies are used. Computed results are in `results/` and figures in `figs/`.

To rebuild the report, run `python report/final/build/build_final.py`; this needs Google Chrome to print the PDF.

`explorer/index.html` is a small browser for the per-video data (chapters, sponsor segments, heatmap and the optimal plan).

## License

Code: MIT (see `LICENSE`). Data comes from YouTube and SponsorBlock (CC BY-NC-SA 4.0); video transcripts are not redistributed.
