"""Run this ONCE per channel on your own computer to get its login (YT_REFRESH_TOKEN).

For another channel add its key: python scripts/youtube_auth.py how

1. In Google Cloud Console, create an OAuth client of type "Desktop app" and download
   its JSON as client_secret.json next to this script.
2. pip install google-auth-oauthlib
3. python scripts/youtube_auth.py
4. Sign in with the Google account that owns your YouTube channel.
5. Copy the three printed values into GitHub: Settings → Secrets and variables → Actions.
"""
import json
import sys
import urllib.request
from pathlib import Path

from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = ["https://www.googleapis.com/auth/youtube.upload", "https://www.googleapis.com/auth/youtube.force-ssl",
          # lets the analytics step see where viewers swipe away (read-only)
          "https://www.googleapis.com/auth/yt-analytics.readonly"]

secret_file = Path(__file__).with_name("client_secret.json")
flow = InstalledAppFlow.from_client_secrets_file(str(secret_file), SCOPES)
creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")
info = json.loads(secret_file.read_text())["installed"]
ask = urllib.request.Request("https://www.googleapis.com/youtube/v3/channels?part=snippet&mine=true", headers={"Authorization": f"Bearer {creds.token}"})
try:
    channel = json.loads(urllib.request.urlopen(ask).read())["items"][0]["snippet"]["title"]
except Exception as e:  # (a Mac's own Python can miss its certificates: the login is fine anyway)
    channel = f"unknown ({type(e).__name__}); the Check setup workflow will tell"
print(f"\nYou signed in to this channel: {channel}")
if len(sys.argv) > 1:
    print("If that isn't the new channel, stop here and run this again.\n\nAdd this one GitHub secret:\n")
    print("Name:   YT_REFRESH_TOKEN_" + sys.argv[1].upper())
    print("Secret:", creds.refresh_token)
else:
    print("\nAdd these as GitHub secrets:\n")
    print("YT_CLIENT_ID      =", info["client_id"])
    print("YT_CLIENT_SECRET  =", info["client_secret"])
    print("YT_REFRESH_TOKEN  =", creds.refresh_token)
