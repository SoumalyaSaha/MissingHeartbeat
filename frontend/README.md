# Frontend

Plain HTML + CSS + vanilla JS, no build step. Served as static files by the
FastAPI backend (`backend/main.py` mounts this directory at `/`).

## Files

- `index.html` - the glass/sage workstation (idle / scanning / verdict /
  abstention / error states) with inline design tokens and components
- `scan.js` - the canvas face-scan animation shown while a video is analyzed

There is no mock mode and no canned response: every verdict, fake score,
X-CLIP/MoonViT score, coherence value and pulse waveform on the page comes
from the backend response.

## Backend contract

Upload: `POST /analyze` (multipart `file`) returns
`{label, prob_fake, verdict_score, appearance:{xclip,moon}, threshold,
abstention, coherence, n_windows, waveforms:{forehead,left_cheek,right_cheek},
ppg_map_png_base64, ...}`.

The backend decides the label with the combined gate: **REAL below 0.20**,
**FAKE above 0.50**, otherwise **LOW CONFIDENCE**; it also abstains when the
encoder gap exceeds 0.55, no usable face is found, or pulse coherence is
unavailable. The frontend displays that label and the underlying values
without re-deciding or inventing any of them.
