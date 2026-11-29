# MatFolio

MatFolio records original opening windows, paper paths and fixed terminal tags for a small picture mat. It retains the original detector image, acquisition footprint and saved findings.

Open sample P-31 or import a calibrated mat photo. Use **Mat opening ledger** to mark a window and inspect the original cells, three candidate openings and labelled terminal positions. **Mounted strip receipt** selects a saved original and reads a separately acquired mount photo at the same positions. It reports reachability separately for each labelled pair, the true acquisition footprint and the original tag pixels. **Native tab sample row** shows individual detector pixels and gaps. The remaining tools examine paper stock and archive the observations.

Open the **T-77 proofing sheet** demo for the **Transmission proofing station** (Mat stock group). It reads the three 16-cell ruler dots as the fixed, orange and blue mother screen wavevectors, then searches every adjustable orange (25–65°) and blue (15–48°) normal-angle pair. Each of the thirteen self and inter-screen transmission fringes — the blue ones including the +2y longitudinal chirp — is checked locally against the 0.8 cycles/unit slow-fringe limit, weak fringes included. The report lists every signable pair, the actual angles and which two-degree registration marks are kept or lost. **Transmission re-press receipt** re-reads a separately photographed press, decodes the side grey patches to sixteenths of a cycle (half steps carrying upward, unsupported patches unknown), and confirms, excludes or holds pending the mother screens and the signed full-field directions.

P-31 is procedural. Green detector samples represent exposed paper where a strip can run. Red and blue marks record fixed terminal labels beside the samples. The registration requires the same raster, orientation and scale on the two photos.

Run `docker compose up -d --build` and open http://127.0.0.1:8293/. The Compose volume persists imported captures and findings.
