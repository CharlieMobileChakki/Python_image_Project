# Flux sample verification (local, not deployed)

Generated exactly two Flux-backed outputs with the sample assets: one male and one female. Provider-reported credits were 3 per image (6 total). No retry renders were made.

| Case | Output | Final frame | Visual result |
|---|---|---:|---|
| Male | `male_tryon.png` | 1368 × 2048 | Full body and crossed-leg pose visible; white shirt reference was not clearly applied because the source navy vest remained. Not a garment-fidelity pass. |
| Female | `female_tryon.png` | 1536 × 2048 | Full-length sari visible; hem covers most footwear naturally and the frame is not cropped. |

The pipeline's automated `accepted` flag was `false` for both samples. Treat these as diagnostic renders, not end-to-end acceptance. The male garment layering needs a follow-up fix before claiming try-on quality is resolved. The female source avatar was an upper-body portrait; the full-length framing came from the individual full-body pose reference.
