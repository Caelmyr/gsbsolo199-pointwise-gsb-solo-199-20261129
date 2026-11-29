# MatFolio

MatFolio records original opening windows, paper paths and fixed terminal tags for a small picture mat. It retains the original detector image, acquisition footprint and saved findings.

Open sample P-31 or import a calibrated mat photo. Use **Mat opening ledger** to mark a window and inspect the original cells, three candidate openings and labelled terminal positions. **Mounted strip receipt** selects a saved original and reads a separately acquired mount photo at the same positions. It reports reachability separately for each labelled pair, the true acquisition footprint and the original tag pixels. **Native tab sample row** shows individual detector pixels and gaps. The remaining tools examine paper stock and archive the observations.

### Wet-bleed split-sample work order

The paper-stock reference of sample P-31 carries five original ink marks (four large marks and one smaller mark). Use **Native mat stock marks** with the ink-mark polygon to save the original mark table, then **Wet bleed split-sample work order** to:

- set the portion area in mm²; each mark yields `floor(area / portion)` portions, capped at two,
- declare the three initial sheet formulas (one or two original mark numbers each; no repeats, every mark covered),
- see the Pareto counts of single marks and pairs that can be named uniquely, including the no-bleed case,
- receive a conditional reserve policy: for every possible red/white initial reading, either no reserve or the one/two-mark reserve strip built only from leftover material.

A work order that another feasible sheet design could improve on one count without reducing the other is flagged `pareto_optimal: false` and must not be adopted. **Wet bleed strip receipt** reads a strip photo along a first-to-last read line: four equidistant slots are initial papers 1–3 and the reserve. A slot reads red when the red channel leads green and blue by at least 60, white when every channel is at least 200, and unread otherwise. Missing initial readings trigger a retake instruction before any reserve is touched; a contradictory strip is returned; **Verify** only unlocks when the readings leave exactly one bleeding-mark set (including no bleed).

P-31 is procedural. Green detector samples represent exposed paper where a strip can run. Red and blue marks record fixed terminal labels beside the samples. The registration requires the same raster, orientation and scale on the two photos.

Run `docker compose up -d --build` and open http://127.0.0.1:8293/. The Compose volume persists imported captures and findings.
