# Privacy policy: content-agent

Last updated: December 21, 2026

content-agent is a personal automation tool used by the owner of the funbruhhs channel to
make and publish short videos to their own YouTube, Instagram and TikTok accounts.

**What it accesses.** Only the owner's own accounts, after the owner signs in. On YouTube it
uploads the owner's videos, reads comments on them to reply, and reads view counts on them.

**What it stores.** Sign-in tokens are kept as encrypted GitHub Actions secrets in the owner's
repository. Video scripts, post records and view counts are stored in the repository's `data/` folder.
Public comment text is processed to write replies and is not stored.

**Sharing.** No data is sold or shared with anyone. Comment text and video scripts are sent to
Anthropic's Claude to write replies and scripts. Data from Google APIs is used only for the
features above, in line with the Google API Services User Data Policy, including its Limited Use rules.

**Other people.** The tool does not collect data about other users beyond the public comments
on the owner's own videos.

**Removal.** Access can be revoked at any time at https://myaccount.google.com/permissions,
which stops the tool from using the account. Deleting the repository deletes all stored data.

**Contact.** Open an issue at https://github.com/mnizamani-25/content-agent/issues.
