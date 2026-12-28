"""How every video on the channel is doing right now, in the log. Only reads.

  python scripts/numbers.py
"""
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from content_agent.config import load_config
from content_agent.publishers import youtube


def table(items: list[dict], now: dt.datetime) -> list[str]:
    """One line per video, most views first."""
    rows = []
    for v in items:
        s = v["statistics"]
        age = (now - dt.datetime.fromisoformat(v["snippet"]["publishedAt"].replace("Z", "+00:00"))).total_seconds() / 3600
        views, likes = int(s.get("viewCount", 0)), int(s.get("likeCount", 0))
        rows.append((views, f"{views:>7} views | {likes:>4} likes ({100 * likes / max(views, 1):.1f}%) | {s.get('commentCount', 0):>3} comments | {age:>5.0f} h old | "
                            f"{views / max(age, 1):>6.1f}/h | {v['contentDetails']['duration'][2:].lower():>5} | {v['status']['privacyStatus']} | {v['id']} | {v['snippet']['title']}"))
    return [line for _, line in sorted(rows, key=lambda r: -r[0])]


def main() -> None:
    for key in ["", *(load_config().get("channels") or {})]:
        if youtube.signed_in(key):
            youtube.use(key)
            show()


def show() -> None:
    api = youtube._service()
    channel = api.channels().list(part="contentDetails,statistics,snippet,brandingSettings", mine=True).execute()["items"][0]
    s = channel["statistics"]
    print(f"CHANNEL {channel['snippet']['title']}: {s.get('subscriberCount')} subscribers, {s.get('viewCount')} views, {s.get('videoCount')} videos")
    about = channel["snippet"]
    print("PAGE", about["title"], "|", about.get("description", "").replace("\n", " / ")[:300], "| banner:", "yes" if channel["brandingSettings"].get("image", {}).get("bannerExternalUrl") else "no",
          "| picture:", about["thumbnails"]["high"]["url"])
    ids, page = [], None
    while True:
        got = api.playlistItems().list(part="contentDetails", maxResults=50, pageToken=page,
                                       playlistId=channel["contentDetails"]["relatedPlaylists"]["uploads"]).execute()
        ids += [i["contentDetails"]["videoId"] for i in got["items"]]
        page = got.get("nextPageToken")
        if not page:
            break
    items = []
    for i in range(0, len(ids), 50):
        items += api.videos().list(part="snippet,statistics,contentDetails,status", id=",".join(ids[i:i + 50])).execute()["items"]
    now = dt.datetime.now(dt.timezone.utc)
    print("\n".join("VIDEO " + line for line in table(items, now)))
    for v in items:
        odd = {k: x for k, x in {**v["status"], **{q: v["contentDetails"].get(q) for q in ("regionRestriction", "contentRating")}}.items()
               if k in ("uploadStatus", "rejectionReason", "failureReason", "madeForKids", "publishAt", "regionRestriction", "contentRating") and x}
        print("STATE", v["id"], v["snippet"]["publishedAt"], odd)
    try:  # needs the extra permission from scripts/youtube_auth.py
        rows = youtube._service("youtubeAnalytics", "v2", scopes=None).reports().query(
            ids="channel==MINE", startDate="2026-12-01", endDate=now.date().isoformat(), dimensions="video", sort="-views", maxResults=50,
            metrics="views,averageViewPercentage,averageViewDuration,subscribersGained,shares").execute().get("rows") or []
        for r in rows:
            print("WATCHED", *r)
        print(f"WATCHED rows: {len(rows)}")
        start, end = "2026-12-01", now.date().isoformat()
        ask = lambda **q: youtube._service("youtubeAnalytics", "v2", scopes=None).reports().query(ids="channel==MINE", startDate=start, endDate=end, **q).execute().get("rows") or []
        print("SOURCES", ask(dimensions="insightTrafficSourceType", metrics="views,averageViewPercentage", sort="-views"))
        try:
            for r in ask(dimensions="video", metrics="views,engagedViews", sort="-views", maxResults=50):
                print("STAYED", r[0], r[1], r[2], f"{100 * r[2] / max(1, r[1]):.0f}%")
        except Exception as e:
            print("STAYED not available:", str(e)[:200])
        for r in rows:
            if r[1] < 50:  # was it ever shown in the Shorts feed?
                print("FEW", r[0], ask(dimensions="insightTrafficSourceType", metrics="views", filters=f"video=={r[0]}"))
        for r in rows:
            if r[1] >= 50:
                curve = ask(dimensions="elapsedVideoTimeRatio", metrics="audienceWatchRatio", filters=f"video=={r[0]}")
                print("CURVE", r[0], " ".join(f"{round(x[0] * 100)}:{x[1]:.2f}" for x in curve if round(x[0] * 100) % 5 == 0 or x[0] < .06))
    except Exception as e:
        print("WATCHED not available:", str(e)[:300])


if __name__ == "__main__":
    main()
