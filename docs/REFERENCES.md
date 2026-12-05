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

## 4. Seoul World Model 2 (NAVER AI Lab / NAVER LABS / KAIST): agentic city simulation
<https://x.com/geonyeong_park/status/2128911123147825417> · <https://seoul-world-model-2.github.io/> · arXiv [2612.05086](https://arxiv.org/abs/2612.05086) (3 Dec 2026)

You type a question in natural language, such as "what would Namsan look like under 50, 100 and 140 mm/h of rain?", and get a generated video of that event at the real location, from street level or from the air. There are five agent stages over one shared scene state: understand the query → geo-ground it → plan the camera → draft the simulation → generate the video. A verifier can send work back to earlier stages.

- **The physics comes from records, not from the video model.** The agent computes event geometry from open data: Copernicus DEM for terrain, building height/floor/use records, OSM waterways and bridges, road networks, and NOAA sun position (1.3° median error). It projects that geometry into each reference view as a mask, such as a flood extent. An image editor then turns the retrieved street-view photos into timed "drafts", and the video world model only fills in the motion between drafts.
- **Camera paths** use Dijkstra over the street-panorama graph, which penalises sparse coverage, then smoothing. Aerial flights interpolate between sparse 360° panoramas.
- **World model:** Cosmos-3 MoT video diffusion fine-tuned on about 1.26M Seoul street and aerial panoramas. Reference images are warped into the target view with depth, and the camera is encoded per patch. One run covers up to 17.3 km.
- **Reported results:** scenario success 31.8% → 83.3% vs SWM1 (66 scenarios), and FVD −27% on street generation.
- **Availability:** no code or weights yet ("coming soon", Apache-2.0 repo with only a README). The paper is CC BY-NC-SA. The training data is licensed map-provider imagery.

**What we learn:** this is close to the J-DTP "AI engine" pitch (flood, shadow) delivered as video instead of a 3D sim. Splitting the work into a deterministic geospatial calculation (flood extent from DEM, shadows from sun position plus building heights) followed by a generative render is the part we can copy now. Our 3DGS corridor already gives metric geometry, so a flood plane computed from DEM and rainfall can be rendered straight into the splat scene with no world model. We can't reproduce the world-model half: it needs about 1M panoramas plus a 16B model, and nothing is released.

## 5. Bilawal Sidhu: 4D reconstruction from geolocated video
<https://x.com/bilawalsidhu/status/2102391212544291072> (22 Sep 2026)

Geolocated 2D video → a separate set of 3D gaussians for each frame → each left in place at the position and time it was captured, so a moving subject (a dog) appears as a trail of frozen copies along its path.

**What we learn:** this is the reverse of what we do now. We *mask out* moving objects (YOLO11 seg) and train one static scene. Per-frame or 4D gaussians would keep traffic and pedestrians as a time-indexed layer anchored in the same ENU frame. That suits J-DTP traffic and evacuation storytelling, such as replaying a real congestion moment on Sudirman. It costs a model for every frame, and it only works as well as the per-frame georeferencing, which is still our weak point (manual anchors, see §2).

## 6. Bilawal Sidhu: Golden Temple digital twin from YouTube video with an agent swarm
<https://x.com/bilawalsidhu/status/2128962576596013397> (4 Dec 2026)

Public aerial and ground-level YouTube clips → one fused 3DGS. Claude Opus and "Neon" agents were given computer-vision tools to *query the splat* as spatial ground truth, and they iterated ("hill climb") to build an editable, sim-ready 3D environment. It took several nights of iteration, not one prompt. The detailed workflow hasn't been published yet; he offered a follow-up post and video.

**What we learn:**
- Mixing aerial and ground clips in one reconstruction is viable. That points to drone or aerial footage as a way to cover the rooftops and building tops that our street-only corridors miss.
- **The splat as an agent's ground truth** is the key idea. An agent with tools like "render view at pose", "measure distance or height", "segment" and "compare to photo" can author clean meshes or CIM objects (LOD2 buildings, kerbs, road furniture) and check them against the reconstruction. That would turn our visual-only 3DGS into the semantic, simulation-ready CIM layer J-DTP asks for.
- Internet video as a capture source fits our no-GPS situation. It has the same anchor problem, so geo-anchoring stays the bottleneck.

**From the replies and a linked thread** (read 2026-12-05):
- **Why bother, when you already have a splat?** Bilawal's earlier post (<https://x.com/bilawalsidhu/status/2126742719926096110>, 28 Nov) answers this. Splats and meshes from world models are "triangle soup", at best semantically classified. If you use the scan as a *reference* and have a VLM agent swarm hill-climb on spatial plus visual similarity, you get a **controllable scene graph of explicit 3D objects** that game and simulation engines can use. The quoted comparison (@abspawnd) shows World Labs splat→mesh against a pure-mesh agent harness; the agent harness has much cleaner wireframes.
- **Scoring recipe** (@victor_explore's tip, which Bilawal endorsed): score from **several fixed camera poses**, otherwise the swarm overfits the hero view. Pair **image similarity (SSIM/LPIPS) with Chamfer distance to the scan's point cloud**, so the agents can't fake geometry with texture.
- **Tooling:** the agents ran on Antigravity ("agy") and Neon, with Opus as the model. He says it burned "quite a few" tokens. A real-time browser version and a full how-to video are in progress, and nothing is public yet.
- **Known failure:** another builder (Disney Galaxy's Edge) reported **drift in long walking videos even with lidar anchoring**. That matches our Track B, whose SfM tail broke after about 109 s. Long clips need chunking or loop closure before this works.

**How it maps to us:** our COLMAP sparse points and the Brush splat are the reference. Scoring is LPIPS from a fixed ring of corridor poses plus Chamfer to the COLMAP points. The output is LOD2 building and kerb meshes in the corridor ENU frame, the CIM surface layer.

## Possible follow-ups (not started)

| Idea | Source | Effort |
|---|---|---|
| Road-layer overlay (OSM lanes/signals clipped to the corridor polygon) in the viewer | SimForge, CIM "surface infrastructure" | S–M |
| Flood-depth water plane / J-DTP sensor pins inside the corridor | J-DTP flood module | M |
| Batch capture: many drives → chunked corridors indexed by road segment | Bliq (6,000 km) | M–L |
| Real GPS logging during capture (phone GPX / Insta360 telemetry) to drop manual anchors | Bliq | S (process) |
| Records-driven flood/shadow layer: flood extent from DEM + rainfall, shadows from sun position + OSM heights, drawn into the splat corridor | SWM2 | M |
| Agent toolset over the splat (render-at-pose, measure, segment) to author LOD2 buildings and kerbs checked against the reconstruction | Bilawal (Golden Temple) | L |
| Dynamic layer: keep the masked vehicles as per-frame gaussians and replay them on a timeline | Bilawal (4D) | M–L |
| Add aerial or drone clips to the street capture for rooftop coverage | Bilawal (Golden Temple) | M |
