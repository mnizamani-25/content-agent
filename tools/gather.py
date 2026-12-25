"""Watch one video with the real code, plus a second transcript by another model to measure accuracy.
Prints the notes encrypted (only the owner's session has the key): the repo and its logs are public."""
import difflib, json, logging, re, subprocess, sys, time
sys.path.insert(0, ".")
from content_agent import learn
from content_agent.config import load_config
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
vid = sys.argv[1]
names = ["gemini-3.7-flash", "gemini-3.6-flash", "gemini-flash-latest", "gemini-3-flash-preview", "gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
names = names[int(sys.argv[2]) % 5:5] + names[:int(sys.argv[2]) % 5] + names[5:]  # each job starts on a different model
t = time.time(); deadline = t + 40 * 60
info = learn.look_up([vid])[vid]
seen = learn.watch(vid, info, names, deadline)
print(f"watched in {time.time()-t:.0f}s by {seen['models']}; said={len(seen['said'])} shown={len(seen['shown'])} missing={seen['missing']}")
words = lambda x: re.findall(r"[a-z0-9']+", x.lower())
try:  # second opinion from a model that wasn't used
    n = -(-info["seconds"] // learn.PART); second = []
    for i in range(n):
        a, b = round(i * info["seconds"] / n), round((i + 1) * info["seconds"] / n)
        txt, m = learn.ask_gemini(vid, learn.SAID.format(a=learn.clock(a), b=learn.clock(b)), a, b, ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-flash-lite-latest"], time.time() + 300)
        second += learn.full_times(txt, a, b)
    A, B = words(" ".join(x for _, x in seen["said"])), words(" ".join(x for _, x in second))
    print(f"agreement with a second transcript ({m}): {difflib.SequenceMatcher(None, A, B, autojunk=False).ratio():.1%} ({len(A)} vs {len(B)} words)")
except Exception as e:
    second = []; print("second transcript failed:", str(e)[:200])
doc = learn.notes(vid, info, seen) + "\n\n## SECOND TRANSCRIPT\n" + "\n".join(f"[{learn.clock(t)}] {x}" for t, x in second)
z = subprocess.run("gzip -9 | openssl cms -encrypt -binary -aes256 -outform DER tools/pub.pem | base64 -w 1000", shell=True, input=doc.encode(), capture_output=True, check=True).stdout.decode()
print("NOTES-BEGIN"); print("\n".join("N:" + ln for ln in z.split())); print("NOTES-END")
