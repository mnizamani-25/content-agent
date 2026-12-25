"""Which Gemini models can watch a YouTube link on this key right now? Prints status only."""
import json, os, time, requests
KEY = os.environ["GEMINI_API_KEY"]; B = "https://generativelanguage.googleapis.com/v1beta"
H = {"x-goog-api-key": KEY}
ms, tok = [], None
while True:
    r = requests.get(f"{B}/models", headers=H, params={"pageSize": 200, **({"pageToken": tok} if tok else {})}, timeout=30).json()
    ms += r.get("models", []); tok = r.get("nextPageToken")
    if not tok: break
names = [m["name"].split("/")[1] for m in ms if "generateContent" in m.get("supportedGenerationMethods", [])]
print(len(names), "generateContent models:"); print(", ".join(names))
for m in ms:
    n = m["name"].split("/")[1]
    if n in names and ("latest" in n or "pro" in n): print("  ", n, m.get("inputTokenLimit"), m.get("outputTokenLimit"), m.get("displayName"))
cands = [n for n in names if n.startswith("gemini") and not any(x in n for x in ("image", "tts", "audio", "live", "embedding", "computer", "robotics", "customtools", "native", "gemma"))]
body = {"contents": [{"parts": [
    {"file_data": {"file_uri": "https://www.youtube.com/watch?v=Ucnu6MlhHo0"}, "video_metadata": {"start_offset": "60s", "end_offset": "90s"}},
    {"text": "Give the [m:ss] timestamp and first five words of the first and last sentence spoken in this clip, and say in 15 words what is on screen."}]}]}
for n in cands:
    t = time.time()
    try:
        r = requests.post(f"{B}/models/{n}:generateContent", headers=H, json=body, timeout=180)
        d = r.json()
        if r.ok:
            c = d["candidates"][0]; txt = "".join(p.get("text", "") for p in c.get("content", {}).get("parts", []))
            print(f"OK   {n:42s} {time.time()-t:5.1f}s in={d['usageMetadata'].get('promptTokenCount')} version={d.get('modelVersion')} | {txt[:260]!r}")
        else:
            e = d.get("error", {}); q = [v.get("quotaId", "") + "=" + str(v.get("quotaValue", "")) for x in e.get("details", []) for v in x.get("violations", [])]
            print(f"{r.status_code}  {n:42s} {time.time()-t:5.1f}s {e.get('status')} {e.get('message','')[:110]!r} {q[:3]}")
    except Exception as ex:
        print("ERR ", n, repr(ex)[:120])
    time.sleep(3)
