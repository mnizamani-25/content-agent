"""Measure how completely a small Gemini model writes down speech, by part length and by how times are asked for.
Prints the transcripts encrypted (only the owner's session has the key): the repo and its logs are public."""
import json, logging, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, ".")
from content_agent import gemini, learn
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
vid, length, model = sys.argv[1], int(sys.argv[2]), sys.argv[3]
CLIP = learn.SAID.replace("Times are positions in the FULL video, so the first line is around [{a}].",
                          "Times count from the start of this clip, so the first line is around [0:00] and the last around [{d}].")
assert CLIP != learn.SAID
CLIP = CLIP.replace("Transcribe this part of a YouTube video. It runs from {a} to {b} of the full video.", "Transcribe this clip. It is {d} long; write down all of it, up to the last word.")
deadline = time.time() + 12 * 60
def one(job):
    size, clip, a, b = job
    p = (CLIP if clip else learn.SAID).format(a=learn.clock(a), b=learn.clock(b), d=learn.clock(b - a))
    t = time.time()
    try:
        text, m = gemini.ask(f"https://www.youtube.com/watch?v={vid}", p, [model], deadline, start=a, end=min(b + 2, length), exact=True, good=lambda x: bool(learn.STAMP.search(x)))
    except Exception as e:
        return {"size": size, "clip": clip, "a": a, "b": b, "error": str(e)[:200]}
    return {"size": size, "clip": clip, "a": a, "b": b, "text": text, "model": m, "took": round(time.time() - t, 1)}
jobs = []
for size in (240, 120):
    n = -(-length // size)
    for clip in (False, True):
        jobs += [(size, clip, round(i * length / n), round((i + 1) * length / n)) for i in range(n)]
with ThreadPoolExecutor(3) as ex: out = list(ex.map(one, jobs))
print("done", len(out), "errors", [o["error"] for o in out if "error" in o], "seconds each", [o.get("took") for o in out])
z = subprocess.run("gzip -9 | openssl cms -encrypt -binary -aes256 -outform DER tools/pub.pem | base64 -w 1000", shell=True,
                   input=json.dumps({"vid": vid, "asked": model, "out": out}).encode(), capture_output=True, check=True).stdout.decode()
print("NOTES-BEGIN"); print("\n".join("N:" + ln for ln in z.split())); print("NOTES-END")
