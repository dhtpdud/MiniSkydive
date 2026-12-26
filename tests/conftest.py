import os
import tempfile

# Starlette's TestClient sends "Host: testserver". The local API guard (skydive_agent.api.security)
# only accepts localhost / IP literals by default, so allow that test-only name here.
os.environ.setdefault("SKYDIVE_ALLOWED_HOSTS", "testserver")

# Never read (or overwrite) the voice profile the developer enrolled on this machine.
os.environ["SKYDIVE_VOICE_PROFILE"] = os.path.join(tempfile.mkdtemp(), "voice_profile.npy")

# Nor the routes MiniSkydive has learned for this user's tasks.
os.environ["SKYDIVE_TASK_ROUTES"] = os.path.join(tempfile.mkdtemp(), "task_routes.jsonl")

# Nor what this user asked it to remember.
os.environ["SKYDIVE_NOTES_DIR"] = tempfile.mkdtemp()
