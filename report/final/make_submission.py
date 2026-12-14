"""Fill in the report's placeholders and print the PDF to hand in.

Usage (from anywhere):
  python3 report/final/make_submission.py --names "A, B, C, D, E, F" \
      --link "https://youtu.be/..." --dp-taught no [--out ~/Desktop/report_submit.pdf]

--dp-taught yes  -> the dynamic program is described as a course method
--dp-taught no   -> it is described as a method beyond the course
Needs Google Chrome. Leaves report_final.html untouched.
"""
import argparse, html, pathlib, subprocess, sys

HERE = pathlib.Path(__file__).resolve().parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

ap = argparse.ArgumentParser()
ap.add_argument("--names", required=True)
ap.add_argument("--link", required=True)
ap.add_argument("--dp-taught", choices=["yes", "no"], required=True)
ap.add_argument("--out", default=str(HERE / "report_submit.pdf"))
a = ap.parse_args()

t = (HERE / "report_final.html").read_text()
link = html.escape(a.link, quote=True)
reps = [
    ("[SHARE LINK]", f'<a href="{link}">{link}</a>'),
    ("[NAMES]", html.escape(a.names)),
    (" · Draft for team review", ""),
]
if a.dp_taught == "yes":
    reps += [("(not in the course topic list; owner to confirm whether it was covered)", "(course method)"),
             ("not in topic list (owner to confirm)", "course")]
else:
    reps += [("(not in the course topic list; owner to confirm whether it was covered)", "(beyond the course)"),
             ("not in topic list (owner to confirm)", "non-course")]
for old, new in reps:
    if old not in t:
        sys.exit(f"placeholder not found: {old!r}")
    t = t.replace(old, new)

src = HERE / "_submit.html"
src.write_text(t)
out = pathlib.Path(a.out).expanduser()
subprocess.run([CHROME, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                "--virtual-time-budget=15000", f"--print-to-pdf={out}", src.as_uri()],
               check=True, capture_output=True)
src.unlink()
print("wrote", out)
