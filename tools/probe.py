"""What can a GitHub runner get from YouTube? Prints results only; saves nothing."""
import json, os, subprocess, sys, requests

IDS = "V_t51u1tBJc Ucnu6MlhHo0 v_poyKo4prk S7KhjpNhsq4 oQdkFPhqaGk o_i3MscQJ70 IpREF5mdP3c".split()

print("== YouTube Data API")
try:
    tok = requests.post("https://oauth2.googleapis.com/token", data={
        "client_id": os.environ["YT_CLIENT_ID"], "client_secret": os.environ["YT_CLIENT_SECRET"],
        "refresh_token": os.environ["YT_REFRESH_TOKEN"], "grant_type": "refresh_token"}, timeout=30).json()["access_token"]
    r = requests.get("https://www.googleapis.com/youtube/v3/videos", params={
        "part": "snippet,contentDetails,statistics", "id": ",".join(IDS)}, headers={"Authorization": f"Bearer {tok}"}, timeout=30)
    for v in r.json().get("items", []):
        s = v["snippet"]
        print(json.dumps({"id": v["id"], "title": s["title"], "channel": s["channelTitle"], "published": s["publishedAt"][:10],
                          "duration": v["contentDetails"]["duration"], "caption": v["contentDetails"].get("caption"),
                          "lang": s.get("defaultAudioLanguage"), "views": v["statistics"].get("viewCount"), "likes": v["statistics"].get("likeCount")}))
    if not r.json().get("items"):
        print("no items:", r.text[:400])
except Exception as e:
    print("data api failed:", repr(e)[:300])

vid = IDS[0]
print("\n== yt-dlp", subprocess.run(["yt-dlp", "--version"], capture_output=True, text=True).stdout.strip())
for client in ["default", "tv", "web_safari", "mweb", "android", "ios", "web_embedded", "tv_embedded"]:
    r = subprocess.run(["yt-dlp", "-J", "--no-warnings", "--extractor-args", f"youtube:player_client={client}",
                        f"https://www.youtube.com/watch?v={vid}"], capture_output=True, text=True)
    if r.returncode == 0:
        d = json.loads(r.stdout)
        vf = [f for f in d.get("formats", []) if f.get("vcodec") not in (None, "none")]
        print(f"{client}: OK formats={len(d.get('formats', []))} video={len(vf)} auto_subs={'en' in (d.get('automatic_captions') or {})} subs={list((d.get('subtitles') or {}))[:5]} title={d.get('title')!r}")
    else:
        print(f"{client}: FAIL {r.stderr.strip()[-220:]}")

print("\n== youtube-transcript-api")
try:
    from youtube_transcript_api import YouTubeTranscriptApi
    t = YouTubeTranscriptApi().fetch(vid)
    print("OK snippets:", len(t.snippets), "|", " ".join(x.text for x in t.snippets[:6])[:200])
except Exception as e:
    print("FAIL", type(e).__name__, str(e)[:200].replace("\n", " "))

print("\n== storyboard host / embed page")
for u in [f"https://i.ytimg.com/vi/{vid}/hqdefault.jpg", f"https://www.youtube.com/embed/{vid}", f"https://www.youtube.com/watch?v={vid}"]:
    try:
        r = requests.get(u, timeout=20)
        print(r.status_code, len(r.content), u, "| bot-check" if "not a bot" in r.text else "")
    except Exception as e:
        print("FAIL", u, e)
