# Slices are drawn in the browser from server-streamed tiles; 3D and Snapshots are drawn on the server

`tt_viewer` drew every panel on the server as a PNG (its ADR 0001). That was workable for 65×82×65 volumes but needed a two-layer trick for panning, an acknowledgement-gated preview for slider scrubbing and a 0.2 s round trip per update. The tomoviewer has to handle volumes up to about 2000×2000×1000, several panels in sync, and per-panel zoom and pan, so the browser draws the 2D slices itself: the server streams 8-bit or 16-bit tiles of a multi-resolution pyramid, and the browser applies window, colormap, zoom and pan. 3D (volume rendering, iso-contours, the Ortho view) stays server-side PyVista on a downsampled Volume, shown through trame. Agent Snapshots and movies are always rendered on the server.

Rejected: keeping everything server-drawn (slow pan/zoom and scrubbing with several panels over a port-forward); drawing 3D in the browser too (a second 3D implementation, and the agent's Snapshots would still need the server path).

## Status

accepted

## Consequences

- There are two code paths that draw a slice: the browser's and the server's Snapshot. They must use the same tiles, window and colormap, and a test must compare them.
- A JavaScript frontend component is needed; trame's silent-drop traps (tt_viewer T1–T4) apply to everything built around it.
- Data stays on the server; the browser receives tiles only. The app binds to localhost and is reached through a forwarded port, as in tt_viewer.


**Amended 2026-11-30 (M5c):** the 3D panels (Ortho view, Volume panel) are drawn in the browser too (WebGL2, from small downsampled data fetched once), because a server render per camera angle was too slow to turn interactively. The server renderer remains for Snapshots and as a fallback. See M5C_FINDINGS.md.
