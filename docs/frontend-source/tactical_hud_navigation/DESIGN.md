---
name: Tactical HUD Navigation
colors:
  surface: '#0f141c'
  surface-dim: '#0f141c'
  surface-bright: '#343942'
  surface-container-lowest: '#090e16'
  surface-container-low: '#171c24'
  surface-container: '#1b2028'
  surface-container-high: '#252a33'
  surface-container-highest: '#30353e'
  on-surface: '#dee2ee'
  on-surface-variant: '#bac9cc'
  inverse-surface: '#dee2ee'
  inverse-on-surface: '#2c3139'
  outline: '#849396'
  outline-variant: '#3b494c'
  surface-tint: '#00daf3'
  primary: '#c3f5ff'
  on-primary: '#00363d'
  primary-container: '#00e5ff'
  on-primary-container: '#00626e'
  inverse-primary: '#006875'
  secondary: '#ffb778'
  on-secondary: '#4c2700'
  secondary-container: '#fd9000'
  on-secondary-container: '#613400'
  tertiary: '#b1ffbf'
  on-tertiary: '#003918'
  tertiary-container: '#22ef7e'
  on-tertiary-container: '#006731'
  error: '#ffb4ab'
  on-error: '#690005'
  error-container: '#93000a'
  on-error-container: '#ffdad6'
  primary-fixed: '#9cf0ff'
  primary-fixed-dim: '#00daf3'
  on-primary-fixed: '#001f24'
  on-primary-fixed-variant: '#004f58'
  secondary-fixed: '#ffdcc1'
  secondary-fixed-dim: '#ffb778'
  on-secondary-fixed: '#2e1500'
  on-secondary-fixed-variant: '#6c3a00'
  tertiary-fixed: '#62ff96'
  tertiary-fixed-dim: '#00e475'
  on-tertiary-fixed: '#00210b'
  on-tertiary-fixed-variant: '#005226'
  background: '#0f141c'
  on-background: '#dee2ee'
  surface-variant: '#30353e'
typography:
  headline-xl:
    fontFamily: Space Grotesk
    fontSize: 48px
    fontWeight: '700'
    lineHeight: 56px
    letterSpacing: -0.02em
  headline-xl-mobile:
    fontFamily: Space Grotesk
    fontSize: 32px
    fontWeight: '700'
    lineHeight: 40px
    letterSpacing: -0.02em
  headline-lg:
    fontFamily: Space Grotesk
    fontSize: 32px
    fontWeight: '700'
    lineHeight: 40px
    letterSpacing: -0.01em
  headline-lg-mobile:
    fontFamily: Space Grotesk
    fontSize: 24px
    fontWeight: '700'
    lineHeight: 32px
    letterSpacing: -0.01em
  headline-md:
    fontFamily: Space Grotesk
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
    letterSpacing: 0em
  headline-sm:
    fontFamily: Space Grotesk
    fontSize: 20px
    fontWeight: '600'
    lineHeight: 28px
    letterSpacing: 0em
  body-lg:
    fontFamily: Chivo
    fontSize: 18px
    fontWeight: '500'
    lineHeight: 26px
    letterSpacing: 0em
  body-md:
    fontFamily: Chivo
    fontSize: 15px
    fontWeight: '400'
    lineHeight: 22px
    letterSpacing: 0.01em
  body-sm:
    fontFamily: Chivo
    fontSize: 13px
    fontWeight: '400'
    lineHeight: 18px
    letterSpacing: 0.01em
  label-lg:
    fontFamily: JetBrains Mono
    fontSize: 14px
    fontWeight: '600'
    lineHeight: 20px
    letterSpacing: 0.05em
  label-md:
    fontFamily: JetBrains Mono
    fontSize: 12px
    fontWeight: '500'
    lineHeight: 16px
    letterSpacing: 0.06em
  label-sm:
    fontFamily: JetBrains Mono
    fontSize: 10px
    fontWeight: '500'
    lineHeight: 14px
    letterSpacing: 0.08em
  telemetry-display:
    fontFamily: JetBrains Mono
    fontSize: 56px
    fontWeight: '700'
    lineHeight: 60px
    letterSpacing: -0.04em
  telemetry-display-mobile:
    fontFamily: JetBrains Mono
    fontSize: 40px
    fontWeight: '700'
    lineHeight: 44px
    letterSpacing: -0.03em
rounded:
  sm: 0.125rem
  DEFAULT: 0.25rem
  md: 0.375rem
  lg: 0.5rem
  xl: 0.75rem
  full: 9999px
spacing:
  gutter: 1rem
  gutter-mobile: 0.75rem
  margin: 1.5rem
  margin-mobile: 1rem
  space-xs: 0.25rem
  space-sm: 0.5rem
  space-md: 0.75rem
  space-lg: 1.25rem
  space-xl: 2rem
---

## Brand & Style

This design system targets mission-critical automotive heads-up displays (HUD) and tactical off-grid ground navigation on ruggedized Android hardware. The aesthetic fuses **Tactical Brutalism** with **Aerospace High-Contrast Precision**: pure deep carbon substrates, structural micro-grids, razor-sharp telemetry indicators, and strict optical hierarchy designed to eliminate cognitive fatigue under direct daylight, infrared-night conditions, and extreme off-road vibrations.

The emotional core is **uncompromising reliability, split-second legibility, and technical authority**. The system communicates absolute situational awareness: system state transitions (GNSS fix, sensor fusion, dead reckoning) are never ambiguous, critical alerts demand immediate peripheral recognition without blinding the operator, and tactile surfaces behave with mechanical confidence.

## Colors

The palette operates in strict dark mode to preserve dark adaptation and optimize HUD projection:

- **Primary (`#00E5FF` - Cyan Intercept):** High-energy electric cyan reserved for primary guidance, active trajectory vectors, forward-looking waypoints, and optical targeting reticles. Provides peak retinal contrast against dark terrain surfaces.
- **Secondary (`#FF9100` - Amber Hazard):** Aviation safety amber for caution advisories, system degradation warnings, dead-reckoning drift thresholds, and terrain proximity alerts.
- **Tertiary (`#00E676` - Tactical Green):** Verified status indicators, optimal satellite lock (RTK/Fused GNSS), nominal system telemetry, and active mission path clearance.
- **Critical / Danger (`#FF1744` - Flash Red):** Absolute abort, loss of inertial tracking, hard collision warnings, and catastrophic system anomalies.
- **Neutral Palette:**
  - Base Substrate (`#070A0E`): Deep obsidian-tinted carbon for maximum contrast and zero OLED backbleed.
  - Surface Mid (`#0F141C` / `#161F2B`): Zinc-slate containers for telemetry instruments, HUD cards, and status modules.
  - Surface Border (`#26354A`): High-definition perimeter lines to anchor floating instruments.
  - Muted Readouts (`#64748B`): Secondary unit labels, azimuth ticks, coordinate degree markers.
  - Crisp Readouts (`#F1F5F9`): High-glance numerical telemetry, bearing values, speed readouts.

## Typography

The typographic hierarchy prioritizes instantaneous recognition at driver viewing distances under high-vibration conditions:

- **Display & Headings (Space Grotesk):** Engineered geometric grotesque with razor-sharp terminals for structural headings, operational mode indicators, and route titles.
- **Operational Body (Chivo):** Robust, high-contrast grotesque optimized for rapid reading of navigation directives, terrain warnings, and advisory logs.
- **Telemetry & Labels (JetBrains Mono):** Fixed-width monospaced metrics for coordinates (MGRS/Lat-Long), azimuth degrees, velocity readings, ETA countdowns, and satellite lock metadata. Prevents visual jitter during rapid real-time metric updates.
- All dynamic data figures must enforce tabular figures (`tnum`) and slash zeroes to eliminate confusion between `0` and `O`.

## Layout & Spacing

The layout is built upon an 8px base grid optimized for horizontal automotive center stacks, digital clusters, and landscape Android tactical mounts:

- **Grid Architecture:** 12-column fluid grid on in-dash displays (`margin: 1.5rem`, `gutter: 1rem`) and a consolidated 4-column layout on portrait handhelds (`margin: 1rem`, `gutter: 0.75rem`).
- **Telemetry Zones:** Critical telemetry (speed, heading tape, active vector) occupies fixed ergonomic optical bands in the upper 40% of HUD projections or the left-hand anchor of dashboard consoles to minimize off-road eye glance duration.
- **Touch Targets:** Mission-critical automotive touch areas mandate minimum hit targets of 56×56dp with minimum 12dp internal margins to guarantee accurate glove-touch actuation under severe vehicle vibration.

## Elevation & Depth

To avoid optical wash and maintain projection clarity, this design system avoids soft organic drop shadows. Depth and hierarchy are articulated purely through **Tonal Surface Layering** coupled with **High-Precision Technical Outlines**:

- **Ground Level (Elevation 0):** Vector topography, satellite imagery, and offline raster maps rendered on base substrate `#070A0E` with 70% luminosity dampening.
- **Flight & Instrument Tier (Elevation 1):** Floating instrument panels, coordinate clusters, and route cards rendered in `#0F141C` with crisp `1px solid #26354A` borders.
- **Critical Alert Tier (Elevation 2):** High-priority warning banners and prompt modals rendered in `#161F2B` accented by an active inner hairline border (`1px solid #FF9100` or `#FF1744`) accompanied by a directional 0px-blur 2px hard perimeter offset.
- **Active Navigation Reticle:** Zero elevation with direct luminescence overlay (`#00E5FF` at 100% opacity with optical vector halos).

## Shapes

Shapes follow a strict, utilitarian **Soft Bevel and Chamfer** visual language (`roundedness: 1`):

- **Radius Scale:** Base radius is 4px (`0.25rem`), medium containers use 8px (`0.5rem`), and large floating instrument modules cap at 12px (`0.75rem`). No circular pill shapes are used; rounded forms are strictly geometric and controlled.
- **Chamfer Accents:** Primary instrumentation cards and state badges use micro 45-degree corner notches (4px chamfer) to evoke mil-spec avionics and ruggedized field telemetry displays.
- **Divider Hairlines:** 1px stroke dividers using high-contrast slate-blue tints maintain modular segregation without visual weight clutter.

## Components

### State Indicators (Navigation Positioning Mode)
Three mandatory operational state indicators anchored in the global status bar:
1. **GNSS Lock:** Solid `#00E676` pip with monospaced constellation count (`3D-RTK [18]`). Outlined in crisp emerald hairline.
2. **Fused Navigation:** Dual-tone `#00E5FF` badge indicating IMU/wheel-odometry + GNSS Kalman filter synthesis (`FUSED / 99.4% CONF`).
3. **Dead Reckoning (DR):** Pulsing `#FF9100` amber indicator with elapsed inertial tracking timer and estimated positional drift ellipse in meters (`DR ACTIVE: +14m/km`).

### Telemetry Readouts & Heading Tape
- **Digital Heading Tape:** Horizontal compass band across the top display boundary. Cardinal points (`N`, `E`, `S`, `W`) in high-contrast cyan `#00E5FF`; numerical ticks every 5 degrees in `#64748B`. Fixed center crosshair reticle.
- **Speed & Vector Clusters:** Monospaced oversized readouts (`telemetry-display`) paired with small uppercase unit indicators (`KM/H`, `M/S`) stacked to the immediate right.

### Buttons & Actuators
- **Primary Tactical Button:** Solid `#00E5FF` background with `#070A0E` high-contrast bold typography for direct route commands. Minimum height 56px.
- **Secondary / Action Button:** `#0F141C` surface with `1.5px solid #26354A` perimeter and `#F1F5F9` text. Active state triggers border shift to `#00E5FF`.
- **Destructive / Abort Button:** `#161F2B` surface with `2px solid #FF1744` and red flashing highlight on tap-and-hold interaction.

### HUD Offline Map Overlays
- **Contour & Topo Lines:** Rendered in low-contrast slate `#1E293B` to maintain vector routing prominence.
- **Route Guidance Polyline:** 6dp width `#00E5FF` neon stroke with 1dp `#FFFFFF` core line for immediate visual locking. Alternate routes rendered in dashed `#64748B`.
- **Waypoints & POIs:** Square diamond glyphs with 2-letter military phonetic codes (`WP-01`, `LZ-ALPHA`).

### Instrument Cards & Telemetry Panels
- Modular dark slate tiles (`#0F141C`) framed by `1px #26354A` borders.
- Top card header houses a monospaced label in `label-sm` tracking with uppercase designation, separated from metrics by a fine horizontal hairline.

### Inputs & Toggles
- **Numeric Off-Grid Inputs:** High-contrast tactical input boxes with stepped increment/decrement rocker paddles (+ / -) sized for gloved fingers.
- **Toggle Switches:** Hard-edged mechanical sliding toggles with distinct color fills: `#00E676` (Enabled) vs `#26354A` (Standby/Off).