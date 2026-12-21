"""Run this ONCE on your own computer to get YT_REFRESH_TOKEN.

1. In Google Cloud Console, create an OAuth client of type "Desktop app" and download
   its JSON as client_secret.json next to this script.
2. pip install google-auth-oauthlib
3. python scripts/youtube_auth.py
4. Sign in with the Google account that owns your YouTube channel.
5. Copy the three printed values into GitHub: Settings → Secrets and variables → Actions.
"""
import json
from pathlib import Path

from google_auth_oauthlib.flow import InstalledAppFlow

SCOPES = ["https://www.googleapis.com/auth/youtube.upload", "https://www.googleapis.com/auth/youtube.force-ssl",
          # lets the analytics step see where viewers swipe away (read-only)
          "https://www.googleapis.com/auth/yt-analytics.readonly"]

secret_file = Path(__file__).with_name("client_secret.json")
flow = InstalledAppFlow.from_client_secrets_file(str(secret_file), SCOPES)
creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")
info = json.loads(secret_file.read_text())["installed"]
print("\nAdd these as GitHub secrets:\n")
print("YT_CLIENT_ID      =", info["client_id"])
print("YT_CLIENT_SECRET  =", info["client_secret"])
print("YT_REFRESH_TOKEN  =", creds.refresh_token)
