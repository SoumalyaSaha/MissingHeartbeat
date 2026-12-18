# Frontend

Plain HTML + CSS + vanilla JS, no build step, no CDN, no external fonts.
Served as static files by the FastAPI backend (`backend/main.py` mounts this
directory at `/`).

## Files

- `index.html` - the workstation (idle / analyzing / verdict /
  low-confidence / error states)
- `styles.css` - design tokens and components (Stitch design system:
  `#0a0e12` surface, `#ff3b4e` heartbeat red, ROI colours, type scale)
- `app.js` - state machine, API wiring, waveform canvas
- `mock.js` - canned responses for demos and screenshots
- `shots.html` - screenshot harness (renders the app in a fixed-size iframe)
- `screenshots/` - current Docker UI and historical state examples

## Mock mode

`?mock=real`, `?mock=fake` or `?mock=low` renders canned responses and never
touches the network (a MOCK badge is shown). Add `&state=idle|
analyzing|real|fake|low|error` to jump straight to a state, e.g.

```
index.html?mock=fake&state=fake
```

## Real mode

- Upload form: `POST /analyze` (multipart `file`) ->
  `{label, prob_fake, coherence, n_windows, waveforms:{forehead,left_cheek,
  right_cheek}, ppg_map_png_base64}`.

The upload score comes from the DFDC-adapted appearance heads. The
API supplies the verdict and abstention interval. Pulse traces and
coherence provide supporting evidence when available. The footer reports
the rounded 422-video validation AUC for the deployed heads.
