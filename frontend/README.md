# Frontend

Plain HTML + CSS + vanilla JS, no build step, no CDN, no external fonts.
Served as static files by the FastAPI backend (`backend/main.py` mounts this
directory at `/`).

## Files

- `index.html` - the workstation (idle / collecting / analyzing / verdict /
  low-confidence / error states)
- `styles.css` - design tokens and components (Stitch design system:
  `#0a0e12` surface, `#ff3b4e` heartbeat red, ROI colours, type scale)
- `app.js` - state machine, API wiring, webcam capture, waveform canvas
- `mock.js` - canned responses for demos and screenshots
- `shots.html` - screenshot harness (renders the app in a fixed-size iframe)
- `screenshots/` - every state at 1280x720 and phone width

## Mock mode

`?mock=real`, `?mock=fake` or `?mock=low` renders canned responses and never
touches the network (a MOCK badge is shown). Add `&state=idle|collecting|
analyzing|real|fake|low|error` to jump straight to a state, e.g.

```
index.html?mock=fake&state=fake
```

## Real mode

- Upload tab: `POST /analyze` (multipart `file`) ->
  `{label, prob_fake, coherence, n_windows, waveforms:{forehead,left_cheek,
  right_cheek}, ppg_map_png_base64}`.
- Webcam tab: `getUserMedia`; a face-guide oval + ROI boxes are overlaid,
  128 frames are collected ("hold still"), the window is recorded with
  `MediaRecorder` and sent to `/analyze`; the verdict updates per window
  while the camera stays live.

`LOW CONFIDENCE` is shown when `prob_fake` is in 0.4-0.6 or coherence is
below 0.08. The verdict is always icon + text, never colour alone; the verdict
card is an `aria-live` region; focus states and
`prefers-reduced-motion` are handled.

The footer accuracy is read from `metrics.json` (copied from
`results/metrics.json` when the final evaluation exists) and shows
"metrics pending" otherwise - it is never hardcoded.
