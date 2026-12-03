# Original references

## 1. Jakarta Digital Twin Platform (J-DTP), strategic proposal (Pemprov DKI Jakarta)

This is the 13-slide proposal the street-view work feeds into. It is not committed here; the copy came from a local cache.

- **Vision:** a predictive policy-simulation engine, not just a city visualisation. Its "Command Center" mock-up shows real-time traffic, rain and water levels, a flood alert engine (25-min forecast, affected RW areas) and an urban-development impact simulator.
- **Foundation: 3D City Information Modeling (CIM)** in four layers: buildings (LOD 2–3 + BIM), surface infrastructure (roads, bridges, vegetation), hydrology (rivers, drainage), and underground utilities.
- **Architecture (anti vendor lock-in, open API, cloud-agnostic):** 1. IoT fabric (1,500+ sensors) → 2. data integration (API gateway / data lake, 15+ OPD) → 3. AI engine with 6 simulation modules (flood, traffic, building shadow, evacuation, air, energy) → 4. stakeholder layer (Governor, OPD analysts, DPRD, citizens via JAKI).
- **Budget:** Rp600 Miliar, of which the 3D CIM core is Rp180M (30%) and the command center/visualisation is Rp45M.
- **Roadmap:** 2026 blueprint + 3D CIM of 50 km² priority area + 500 sensors. 2027 AI engine + immersive command center. 2028 pilot in 3 zones, then full operation.

**Where this repo fits:** it is a fast, low-cost capture path for the *surface infrastructure* layer of the CIM. It turns ordinary driving video into georeferenced street-level 3DGS that is embedded in the macro 3D map (Google Photorealistic 3D Tiles today). The open formats (3D Tiles 1.1, glTF `KHR_gaussian_splatting`, SPZ, an engine-agnostic manifest) match the proposal's anti-lock-in requirement.

## 2. Bliq / Julian Glaab: Helsinki street reconstruction from vehicle video
<https://x.com/tokufxug/status/2126860260396957726>

An autonomous vehicle drove about 6,000 km during Slush (2.5 days). COLMAP reconstructed the city geometry, GPS corrected the scale, AI removed the sky and moving objects, and the result was converted to 3DGS that you can explore in a browser.

**Same pipeline shape as ours:** frames → semantic masks (sky/dynamic) → COLMAP → GPS similarity alignment → 3DGS → web. It differs in that it has real GPS; our test videos need manual geo-anchors. It is evidence that the approach scales to city-wide capture when the vehicle logs GPS.

## 3. SimForge / Anuj Gupta: 3D city reconstruction + HD-map layers
<https://x.com/tokufxug/status/2128302552165044716>

Reconstructed cities (from aerial and vehicle footage) overlaid with HD-map layers (lanes, intersections, traffic signals) for autonomous-driving simulation and route planning. It covers 10 cities in Japan, the US and Europe.

**Relevant next step for this repo:** semantic overlays on the street corridor, such as lanes, intersections, signals and later J-DTP data (flood depth, traffic). The corridor manifest's ENU frame and the trajectory spline are the natural anchor for such layers.

## Possible follow-ups (not started)

| Idea | Source | Effort |
|---|---|---|
| Road-layer overlay (OSM lanes/signals clipped to the corridor polygon) in the viewer | SimForge, CIM "surface infrastructure" | S–M |
| Flood-depth water plane / J-DTP sensor pins inside the corridor | J-DTP flood module | M |
| Batch capture: many drives → chunked corridors indexed by road segment | Bliq (6,000 km) | M–L |
| Real GPS logging during capture (phone GPX / Insta360 telemetry) to drop manual anchors | Bliq | S (process) |
