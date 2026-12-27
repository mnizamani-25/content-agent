---
name: verify
description: Check a change to this project from start to finish before calling it done - the tests, the workflows, and with your own eyes or ears the thing that changed (a picture, a video, a voice, a Telegram message). Use after every change to the code, workflows, prompts or scripts, before you push or say it works.
---

# Verify

"The tests pass" isn't "it works". Look at the result the way the viewer or the owner will.

1. **Tests**: `scripts/test_all.sh` (under a minute). A change in behaviour gets a test that fails without it.
2. **Workflows** you touched: `actionlint -ignore 'unexpected key "queue"' .github/workflows/*.yml`. Only free machines, no
   ANTHROPIC_API_KEY, no new paid service (`tests/test_free.py` guards this).
3. **See or hear what changed**:
   - *How something looks*: film the same moment before and after with `content_agent/studio/shoot.py job.json out.jpg --stills 1.0,9.0`,
     put the two next to each other, and open the picture. If you can't tell which is better, it isn't: take it out.
   - *Motion or timing*: film it (`film.yml`) and look at pictures from the whole video, not only the first second.
   - *A voice or a mix*: you can't hear. `scripts/watch_ours.py` lets Gemini listen; the owner decides on voices.
   - *A prompt or rule for the agents*: run the **Make today's reel** workflow as a test (dry run) and read the script it wrote.
   - *A workflow*: run it for real once and read its log to the end. Green can still mean it skipped the work.
4. **Fixed something? Check again.** The fix is new and nobody has seen it. Then look for the same mistake elsewhere.
5. **Say what you didn't check.** Never report something as working when you only expect it to.
