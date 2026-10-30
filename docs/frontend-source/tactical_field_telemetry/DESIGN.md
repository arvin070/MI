---
name: Tactical Field Telemetry
colors:
  surface: '#0e102e'
  surface-dim: '#0e102e'
  surface-bright: '#353656'
  surface-container-lowest: '#090b29'
  surface-container-low: '#171937'
  surface-container: '#1b1d3b'
  surface-container-high: '#252746'
  surface-container-highest: '#303251'
  on-surface: '#e0e0ff'
  on-surface-variant: '#cfc5b6'
  inverse-surface: '#e0e0ff'
  inverse-on-surface: '#2c2e4d'
  outline: '#989082'
  outline-variant: '#4c463a'
  surface-tint: '#ddc48b'
  primary: '#ffebc2'
  on-primary: '#3e2e03'
  primary-container: '#e8ce94'
  on-primary-container: '#6a5728'
  inverse-primary: '#6f5c2d'
  secondary: '#bfc2ff'
  on-secondary: '#282b60'
  secondary-container: '#41447a'
  on-secondary-container: '#b1b3f2'
  tertiary: '#ecebff'
  on-tertiary: '#1f2676'
  tertiary-container: '#cacdff'
  on-tertiary-container: '#4a52a1'
  error: '#ffb4ab'
  on-error: '#690005'
  error-container: '#93000a'
  on-error-container: '#ffdad6'
  primary-fixed: '#fbe0a4'
  primary-fixed-dim: '#ddc48b'
  on-primary-fixed: '#251a00'
  on-primary-fixed-variant: '#564517'
  secondary-fixed: '#e0e0ff'
  secondary-fixed-dim: '#bfc2ff'
  on-secondary-fixed: '#12144a'
  on-secondary-fixed-variant: '#3e4278'
  tertiary-fixed: '#e0e0ff'
  tertiary-fixed-dim: '#bdc2ff'
  on-tertiary-fixed: '#030a62'
  on-tertiary-fixed-variant: '#373f8d'
  background: '#0e102e'
  on-background: '#e0e0ff'
  surface-variant: '#303251'
typography:
  headline-xl:
    fontFamily: Space Grotesk
    fontSize: 36px
    fontWeight: '700'
    lineHeight: 44px
    letterSpacing: -0.02em
  headline-xl-mobile:
    fontFamily: Space Grotesk
    fontSize: 28px
    fontWeight: '700'
    lineHeight: 36px
    letterSpacing: -0.01em
  headline-lg:
    fontFamily: Space Grotesk
    fontSize: 28px
    fontWeight: '600'
    lineHeight: 36px
    letterSpacing: -0.01em
  headline-lg-mobile:
    fontFamily: Space Grotesk
    fontSize: 22px
    fontWeight: '600'
    lineHeight: 28px
    letterSpacing: 0em
  headline-md:
    fontFamily: Space Grotesk
    fontSize: 20px
    fontWeight: '600'
    lineHeight: 26px
    letterSpacing: 0.01em
  body-lg:
    fontFamily: Geist
    fontSize: 16px
    fontWeight: '400'
    lineHeight: 24px
  body-md:
    fontFamily: Geist
    fontSize: 14px
    fontWeight: '400'
    lineHeight: 20px
  body-sm:
    fontFamily: Geist
    fontSize: 12px
    fontWeight: '400'
    lineHeight: 16px
  label-lg:
    fontFamily: JetBrains Mono
    fontSize: 14px
    fontWeight: '500'
    lineHeight: 18px
    letterSpacing: 0.05em
  label-md:
    fontFamily: JetBrains Mono
    fontSize: 12px
    fontWeight: '500'
    lineHeight: 16px
    letterSpacing: 0.08em
  label-sm:
    fontFamily: JetBrains Mono
    fontSize: 10px
    fontWeight: '600'
    lineHeight: 14px
    letterSpacing: 0.12em
spacing:
  gutter: 1rem
  gutter-mobile: 0.5rem
  margin: 1.5rem
  margin-mobile: 0.75rem
  space-xs: 0.25rem
  space-sm: 0.5rem
  space-md: 0.75rem
  space-lg: 1.25rem
  space-xl: 2rem
---

## Brand & Style
This design system provides an operational, high-contrast, offline-first navigation and field telemetry interface. Targeted at field operatives, maritime navigators, search-and-rescue teams, and expedition specialists, the UI balances ruthless utility with a calibrated, utilitarian elegance drawn from naval instrumentation and aviation heads-up displays (HUDs).

The visual aesthetic combines Tactical HUD, Minimal Technical Utility, and Precision Instrument styling. The interface rejects unnecessary embellishment, decorative gradients, and floating drop shadows in favor of crisp delineation, coordinate data framing, modular instrument panels, and ultra-high legible data readouts. Operating primarily in low-light and high-glare environments, the system delivers immediate spatial orientation, waypoint clarity, and critical telemetry at a glance.

## Colors
The palette is rooted in the high-contrast synergy of deep ink-navy depths and warm champagne-sand phosphors:

- **Primary (`#E8CE94` / Chalky Sand):** The primary active illumination color. Used for high-priority telemetry readouts, targeted reticles, active waypoints, directional vectors, and critical headings.
- **Secondary (`#272A5F` / Nile Blue):** The foundational substrate tone. Used for structural panels, tactical overlays, secondary navigation chrome, and inactive grid lines.
- **Tertiary (`#5058A8` / Signal Indigo):** Accent mid-tone used for secondary instrument borders, active track trails, auxiliary sensor status, and intermediate focus states.
- **Neutral Surface (`#131533` / Abyssal Navy):** Deep operational background engineered for ambient night mode and battery conservation across field OLED displays.
- **Operational Status Accents:** Functional alerts use muted tactical amber (`#E09B4C`) for sensor cautions and subdued signal red (`#D9534F`) for telemetry lock failures or perimeter alerts, ensuring they do not overpower the Chalky/Nile balance.

## Typography
Typography is split into three disciplined roles:
1. **Coordinates, Bearings, and Telemetry (JetBrains Mono):** Monospaced, tabular numbers are mandatory for bearing figures, GPS fixes, azimuth rings, and timestamp logs to prevent layout jitter during live updates. All labels default to uppercase tracking.
2. **Structural Headings (Space Grotesk):** Engineered geometric grotesque providing angular authority and industrial legibility for sector designations, mode switchers, and mission alerts.
3. **Descriptive Narrative and Readouts (Geist):** Clean, neutral sans-serif delivering fatigue-free reading for terrain notes, offline cache summaries, and layer configuration text.

## Layout & Spacing
The layout follows a modular instrumentation cockpit structure using a dense 12-column grid on desktop and multi-pane displays, collapsing into a 4-column HUD layout on handheld mobile terminals.

- **HUD Safe Margins:** Outer display boundaries maintain an unobstructed perimeter reserve (`margin` / `margin-mobile`) to prevent bezel cutoff on ruggedized handheld casings.
- **Rhythm & Density:** Layout elements are calibrated to a tight 4px baseline, emphasizing spatial economy and immediate access to tactical data clusters.
- **Telemetry Docking:** Primary instruments (compass roses, pitch/roll ladders, altitude bars) dock persistently to screen peripheries, framing the central interactive topographic viewport.

## Elevation & Depth
Depth is created through tactical planar layering and low-contrast borders rather than traditional diffused drop shadows, ensuring screen clarity in direct sunlight and night-vision conditions:

- **Base Layer (Level 0):** Cartographic viewport, satellite mosaic, or offline vector grid rendered against `#131533`.
- **Instrument Layer (Level 1):** Floating instrument panels, coordinate readouts, and telemetry overlays use solid `#272A5F` with 90% opacity and a 1px structural stroke in `#5058A8` (or 20% alpha `#E8CE94`).
- **HUD Reticle Layer (Level 2):** Waypoint reticles, vector indicators, and active course paths render directly atop instruments in pure `#E8CE94`.
- **System Dialog Layer (Level 3):** Modal mission prompts and critical battery/loss-of-signal warnings stack above with a 1px solid `#E8CE94` keyline boundary and backdrop dimming.

## Shapes
In line with tactical heads-up display conventions and military-grade hardware interfaces, the shape language uses pure sharp corners (`roundedness: 0`). 

- Corners are 90-degree right angles or 45-degree chamfered cuts on telemetry cards and status tags.
- Panels, data chips, buttons, and reticle viewports use strict rectilinear geometry, reinforcing an uncompromising, industrial precision.

## Components

### Action Triggers & Buttons
- **Primary Tactical Buttons:** Solid `#E8CE94` fill with `#131533` bold monospaced typography. Zero border radius. Sharp rectangular geometry with 1px inset corner notches. Hover/Active swaps to inverted `#131533` background with solid 2px `#E8CE94` boundary.
- **Secondary / HUD Buttons:** Transparent background, 1px perimeter border in `#5058A8`, typography in `#E8CE94`. Pressed state illuminates with 20% `#E8CE94` surface wash.

### Telemetry Badges & Chips
- Compact, sharp-edged chips displaying satellite lock status (`SAT 11/12`), MGRS/UTM coordinate readouts, and power levels.
- Background in `#272A5F` with 1px border. Status indicator dots are 4px square LEDs (green/amber/sand).

### Telemetry & Instrument Cards
- Rectilinear panels wrapping compass data, waypoints, and elevation profiles.
- Framed with 1px `#272A5F` borders and `#E8CE94` 4px corner tick-marks simulating HUD bracket optics.

### Input Fields & Search Bars
- Monospaced inputs for coordinate entry and waypoint naming.
- Flat `#131533` fill, 1px bottom border in `#5058A8` which switches to `#E8CE94` when focused, accompanied by a blinking rectangular block cursor.

### Toggles, Checkboxes & Radio Reticles
- **Checkboxes:** 14px square boxes with 1px outline in `#E8CE94`. Checked state features a solid central `#E8CE94` 6px square block.
- **Radios:** Diamond-shaped framing with a centered solid diamond indicator when active.

### Bearing / Compass HUD Tape
- Horizontal scrollable azimuth band anchored to the top of the interface. Sub-degree tick marks rendered in `#5058A8`, cardinal points (`N`, `E`, `S`, `W`) in high-visibility `#E8CE94` with a fixed center lubber line.