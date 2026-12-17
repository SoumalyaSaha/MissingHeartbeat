"""Copy and crop browser screenshots into results/ui/."""

import os
from PIL import Image

BASE = r"C:\Users\soumalyasaha\.cache\opencode\browser-exports\40f6766aca36c24a38929436e7bcbe4c3cdc1e3e7cdd70fd913293232d08a83b"
OUT = r"D:\heartbeat\results\ui"
DPR = 1.25

desktop = {
    "idle": "ff5c2fac-8ac0-4065-aa74-de2b2e34a25b",
    "collecting": "bf9de431-fb27-419e-84fb-be50e73ff10f",
    "analyzing": "65351c7f-dfb8-4171-b2c8-43f8ee5cfe91",
    "real": "04268fb5-97c6-4671-b29b-f8526a2fcb36",
    "fake": "bc5ed11a-cd62-4c4d-a968-f188642592de",
    "low": "7b25b87f-a307-4112-85cc-8664385b8505",
    "error": "1824bd7d-152b-467d-bcd5-31b1b005d257",
}
mobile = {
    "idle": ("c674a7f8-4168-40cd-b599-56fd98a77745", 1737),
    "collecting": ("197c7dce-52e3-4d8f-8fc1-9af5c7033eb3", 1798),
    "analyzing": ("3e940112-6b4f-4783-9e01-91a73b257eac", 1701),
    "real": ("d3c289ab-95f4-4290-bfc9-9f47e3b947a7", 1634),
    "fake": ("55b94d27-0da1-44da-b921-2e6171bcdbc6", 1634),
    "low": ("8ab49e6b-ce7a-498a-981f-5a2c506dfa2e", 1701),
    "error": ("df406367-6c95-4dae-be08-d9ae3a2740d9", 2290),
}

os.makedirs(OUT, exist_ok=True)

for k, d in desktop.items():
    im = Image.open(os.path.join(BASE, d, "0", "screenshot.jpeg"))
    im = im.crop((0, 0, int(round(998 * DPR)), int(round(562 * DPR))))
    im.save(os.path.join(OUT, f"desktop_{k}.png"))

for k, (d, h) in mobile.items():
    im = Image.open(os.path.join(BASE, d, "0", "screenshot.jpeg"))
    im = im.crop((0, 0, int(round(390 * DPR)), int(round(h * DPR))))
    im.save(os.path.join(OUT, f"mobile_{k}.png"))

print("saved", len(desktop) + len(mobile), "screenshots to", OUT)
