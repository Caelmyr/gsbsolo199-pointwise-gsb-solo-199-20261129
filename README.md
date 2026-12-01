# MatFolio

MatFolio records original opening windows, paper paths and fixed terminal tags for a small picture mat. It retains the original detector image, acquisition footprint and saved findings.

Open sample P-31 or import a calibrated mat photo. Use **Mat opening ledger** to mark a window and inspect the original cells, three candidate openings and labelled terminal positions. **Mounted strip receipt** selects a saved original and reads a separately acquired mount photo at the same positions. It reports reachability separately for each labelled pair, the true acquisition footprint and the original tag pixels. **Native tab sample row** shows individual detector pixels and gaps. The remaining tools examine paper stock and archive the observations.

P-31 is procedural. Green detector samples represent exposed paper where a strip can run. Red and blue marks record fixed terminal labels beside the samples. The registration requires the same raster, orientation and scale on the two photos.

**Paired mat stock change** can separate genuine stock change from a lamp change between the two photos. Frame the work area (its left edge is horizontal position 0 and its right edge 3) and list the control-strip columns with the row span to read on each. Only sites measured in both photos count; each retained strip's raw new-minus-old grey is the median of its shared sites, and a strip with no shared sites is never filled in. The workbench enumerates retained-strip subsets and adopts a straight lamp-bias line that fits every retained strip within one grey level while keeping the absolute correction at both work-area edges at or below 32 grey levels, preferring the most retained strips, then the least disturbance, then the smallest slope. The retained strips, shared point counts, fitted line and correction envelope are stored with the saved finding and reproduced from the original captures.

For the two-point review, open the saved finding and mark both original positions on each of the two photos. Any position missing from either photo stays pending. Otherwise the verdict tests **every** admissible lamp-bias line (the same strip fit and 32-level limits), never the order-preview line alone: all lines leaving both positions darker by at least 17 grey levels confirm the finding, no line doing so retracts it, and a mixed result leaves it undetermined.

Run `docker compose up -d --build` and open http://127.0.0.1:8293/. The Compose volume persists imported captures and findings.
