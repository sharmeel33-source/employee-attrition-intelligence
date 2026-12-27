"""Re-fetch the dataset from IBM's repository and verify it: python scripts/download_data.py"""
import hashlib
import sys
import urllib.request
from pathlib import Path

URL = ("https://raw.githubusercontent.com/IBM-Labs/employee-attrition-aif360/"
       "master/data/emp_attrition.csv")
SHA256 = "a5c31e38bd7fafc9bc333884eb181b06b41b8e5e488e8f7ccb27199fb3be7659"
TARGET = Path(__file__).resolve().parents[1] / "data" / "raw" / "emp_attrition.csv"

content = urllib.request.urlopen(URL, timeout=60).read()
digest = hashlib.sha256(content).hexdigest()
if digest != SHA256:
    sys.exit(f"Checksum mismatch ({digest}); the file upstream has changed. Nothing written.")
TARGET.write_bytes(content)
print(f"Wrote {TARGET} ({len(content)} bytes, checksum verified)")
