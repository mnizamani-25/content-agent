"""Watch a video with the real code but only the small Gemini models, to measure what's still missing in the worst case.
Prints the transcripts encrypted (only the owner's session has the key): the repo and its logs are public."""
import json, logging, subprocess, sys, time
sys.path.insert(0, ".")
from content_agent import learn
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
vid, length, names = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(",")
t = time.time()
seen = learn.watch(vid, length, names, time.time() + 12 * 60, picky=False)
print(f"watched in {time.time() - t:.0f}s: {len(seen['said'])} said, {len(seen['again'])} only the second time, {len(seen['shown'])} shown, lost {seen['lost']:.3f}, missing {seen['missing']}, {seen['models']}")
z = subprocess.run("gzip -9 | openssl cms -encrypt -binary -aes256 -outform DER tools/pub.pem | base64 -w 1000", shell=True,
                   input=json.dumps({"vid": vid, "names": names, "seen": seen}).encode(), capture_output=True, check=True).stdout.decode()
print("NOTES-BEGIN"); print("\n".join("N:" + ln for ln in z.split())); print("NOTES-END")
