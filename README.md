# MatFolio

MatFolio records original opening windows, paper paths and fixed terminal tags for a small picture mat. It retains the original detector image, acquisition footprint and saved findings.

Open sample P-31 or import a calibrated mat photo. Use **Mat opening ledger** to mark a window and inspect the original cells, three candidate openings and labelled terminal positions. **Mounted strip receipt** selects a saved original and reads a separately acquired mount photo at the same positions. It reports reachability separately for each labelled pair, the true acquisition footprint and the original tag pixels. **Native tab sample row** shows individual detector pixels and gaps. The remaining tools examine paper stock and archive the observations.

P-31 is procedural. Green detector samples represent exposed paper where a strip can run. Red and blue marks record fixed terminal labels beside the samples. The registration requires the same raster, orientation and scale on the two photos.

Run `docker compose up -d --build` and open http://127.0.0.1:8293/. The Compose volume persists imported captures and findings.
