# HiVis masked tile inspection

3 December 2026. A single analyst inspected both eight-tile sheets with group assignments and expression results absent from the image. White outlines mark the focal cell, cyan the focal nuclear mask, amber the 3 µm buffer, and grey surrounding outlines. The retain/exclude rules use geometry and the deposited empty mask. Tile review checked alignment and gross artifacts. It did not determine the primary cell-selection rule.

| Sheet | Observation |
|---|---|
| [Mouse 1](rep1_blinded_tiles.png) | The focal masks lie inside the segmented cells. The buffer crosses the focal cell outline in examples such as tiles 2 and 7. Surrounding contours and visible cell edges align at this scale. |
| [Mouse 2](rep2_blinded_tiles.png) | Several buffers approach or cross the owner outline, including tiles 2 and 4. Tile 8 shows two nuclei under one cell outline. Background is visible in tiles 1 and 3, with the focal shapes inward of the visible border. |

These observations support the coordinate registration check. The complete cell/bin overlap and empty-mask exclusions are in each mouse's cell and geometry tables.

## Native Xenium GSM9295279

[Eight masked DAPI crops](GSM9295279/blinded_native_tiles.png) use max projections of 14 source planes at 0.2125 µm/px. Most focal cyan outlines overlie DAPI signal. Tiles 3 and 7 show projected nuclear signal extending beyond the supplied focal mask. The relation between the ring and the assigned cell varies even over this small sample, with visible crossings in tiles 3, 5 and 7. Tile 4 shows a small second nuclear segment whose identity cannot be determined from the projection. The projected DAPI channel checks registration with nuclei. It does not supply an independent membrane boundary or distinguish superposed depth planes. Independent masked morphology review and a validated membrane readout remain necessary for absolute cellular localization.
