# Offline Drive — console

The operator-facing console for the `G2_OFFLINE_V1` stack. Runs with the radio
off, which is the point of the whole system.

```
.venv/bin/python -m scripts.export_frontend_fixtures   # refresh the data
.venv/bin/python -m http.server 8731 --directory frontend
```

`file://` will not work — the fixtures are fetched, and browsers block that for
local files. Any static server does.

## What this is built from

The screens began as a Stitch export (kept unmodified in `docs/frontend-source/`
for reference: 7 screens × 2 directions, plus its design tokens). Two things in
that export made it unusable as shipped, and both are fixed here.

**It could not run offline.** The export pulled Tailwind from `cdn.tailwindcss.com`
and three font families plus Material Symbols from Google's CDNs. A console for a
system whose defining property is zero network dependency cannot fetch its own
stylesheet. Tailwind is replaced by a hand-written stylesheet carrying the same
token model, the icon font by inline SVG, and the webfonts by a stack that asks
for the Stitch families by name and falls back to what Android already ships
(Roboto / Roboto Mono). Verified: loading the console issues **no request to any
host but the one serving it**.

**The data was invented.** The export displayed `RTK-FIX [18 SAT]`, `THERM 39°C`,
`VOLT 14.2V`, `nand_temp: 54°C`, `99.4% CONF`, `map-match prob 99.2%` and a
`RECOVERY QUEUE`. None of those exist anywhere in this backend — there is no RTK,
no satellite count in the contract, no thermal or voltage sensor, no NAND
telemetry and no match probability. Every number on screen now comes from
`frontend/data/*.json`, written by `scripts/export_frontend_fixtures.py` from the
running system and its stage artifacts. Where the backend has no answer, the
field renders as `—` rather than being filled in.

## What changed in the design

The export showed the happy path on every screen: `FUSED` positioning and a
`RELIABLE` speed. On recorded driving the gate rates **5.0%** of samples
RELIABLE, 33.5% DEGRADED and 61.4% UNRELIABLE, so that is the rare case, not the
normal one. The console is built around the normal one:

- the speed read-out stays visible when the prediction is DEGRADED or
  UNRELIABLE, de-emphasised and labelled, because hiding it would leave the
  screen blank for most of a drive;
- the σ band is drawn around the speed rather than quoted as a number, and the
  sparkline shows σ against the two frozen gate cuts, so it is visible *why* a
  reading was downgraded;
- the gate's own `reasons[]` are surfaced verbatim, never paraphrased;
- a trip's reliability mix is a stacked bar on both the list row and the detail
  view — the honest summary of a drive is the mix, not the distance;
- decorative instrumentation (heading tape, thermal, voltage, satellite count)
  is gone. Nothing on screen is there to look technical.

The maps screen states plainly that the 12 downloaded `.mwm` files are stored but
not routable, and the storage note quotes the measured 5.3 KB/sample.

## iPhone

The console is an installable PWA. Served over HTTPS and opened in Safari,
Share → Add to Home Screen gives a fullscreen app with its own icon that runs in
airplane mode — no Mac, no App Store, no developer account. `sw.js` precaches all
17 assets; `manifest.webmanifest` and the `apple-*` meta tags are what Safari
actually reads (it ignores the manifest for the Home Screen icon and status bar).

The service worker is for that path only. Both native builds strip it, because
inside a WebView the asset interceptor already serves from the bundle and a
second cache could outlive an app update and serve stale files.

See `ios/README.md` for the native WKWebView build, and `android/README.md` for
the APK.

## Files

| | |
|---|---|
| `index.html` | shell and all five screens |
| `app.css` | design tokens and components, no framework |
| `app.js` | rendering, canvas maps, sparkline, no dependencies |
| `data/*.json` | fixtures exported from the backend |

The map views draw the real recorded track and the real computed route on a
canvas from their coordinate arrays. There is no tile layer, online or offline —
tiles are the obvious next piece of work, and would come from the installed
region rather than a tile server.

## Wiring it to the live system

`app.js` reads its state from `data/*.json` once at boot and replays a recorded
window. Replacing `boot()`'s `fetch` with a bridge to `OfflineSystem.status()`
and the per-sample outputs is the only change needed; the render functions
already take the shapes the controller emits.

## Native live mode

When the Android `OfflineDrive` bridge is present, `live.js` opens a separate live
screen without fetching fixtures. It consumes the embedded controller's latest
snapshot, renders raw and matched positions separately, and sends start/stop and
destination commands. Replay is selected explicitly. See
[Android live runtime](../android/LIVE_RUNTIME.md) for packaging and limitations.
