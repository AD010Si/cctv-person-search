# M4: natural-language person search (Market-1501 attributes)

196 generated queries over 750 held-out Market-1501 identities. A crop is relevant if its identity has all requested attributes. Results are macro averages across queries.

Proxy tracks pool normalized features per identity and camera. These groups use ground-truth labels. P@10 is the fraction of relevant crops in the first ten. Hit@10 counts queries with at least one such crop.

The adapter trains on phrasing B. The primary text results use phrasing A. Attribute heads receive structured constraints directly. The center-crop comparison uses CLIP B/16 only.

| model | method | mAP | P@10 | hit@10 | mAP, proxy tracks |
|---|---|---:|---:|---:|---:|
| – | random expectation | – | 0.053 | – | – |
| clip-vit-base-patch16 | zero-shot | 0.162 | 0.321 | 0.709 | 0.204 |
| clip-vit-base-patch16 | zero-shot, training wording (B) | 0.142 | 0.267 | 0.663 | – |
| clip-vit-base-patch16 | zero-shot, standard center crop | 0.170 | 0.327 | 0.760 | – |
| clip-vit-base-patch16 | attribute heads (structured query) | 0.178 | 0.372 | 0.760 | 0.213 |
| clip-vit-base-patch16 | adapter (text query) | 0.204 | 0.363 | 0.668 | 0.239 |
| clip-vit-base-patch16 | adapter, training wording (B) | 0.204 | 0.337 | 0.622 | – |
| clip-vit-large-patch14 | zero-shot | 0.141 | 0.279 | 0.658 | 0.180 |
| clip-vit-large-patch14 | zero-shot, training wording (B) | 0.134 | 0.282 | 0.709 | – |
| clip-vit-large-patch14 | attribute heads (structured query) | 0.149 | 0.308 | 0.730 | 0.181 |
| clip-vit-large-patch14 | adapter (text query) | 0.202 | 0.328 | 0.689 | 0.244 |
| clip-vit-large-patch14 | adapter, training wording (B) | 0.203 | 0.335 | 0.673 | – |
| siglip-base-patch16-224 | zero-shot | 0.245 | 0.456 | 0.857 | 0.309 |
| siglip-base-patch16-224 | zero-shot, training wording (B) | 0.195 | 0.382 | 0.745 | – |
| siglip-base-patch16-224 | attribute heads (structured query) | 0.244 | 0.451 | 0.857 | 0.288 |
| siglip-base-patch16-224 | adapter (text query) | 0.268 | 0.439 | 0.883 | 0.319 |
| siglip-base-patch16-224 | adapter, training wording (B) | 0.249 | 0.420 | 0.806 | – |

mAP per query family (crops):

| model | method | 1 attribute (28) | gender + top (16) | top + bottom (38) | gender + carrying (6) | gender + top + bottom (57) | top + bottom + carrying (51) |
|---|---|---:|---:|---:|---:|---:|---:|
| – | relevant fraction | 0.244 | 0.057 | 0.022 | 0.098 | 0.014 | 0.008 |
| clip-vit-base-patch16 | zero-shot | 0.443 | 0.374 | 0.093 | 0.250 | 0.100 | 0.050 |
| clip-vit-base-patch16 | attribute heads (structured query) | 0.500 | 0.289 | 0.118 | 0.323 | 0.100 | 0.081 |
| clip-vit-base-patch16 | adapter (text query) | 0.487 | 0.394 | 0.117 | 0.352 | 0.166 | 0.079 |
| clip-vit-large-patch14 | zero-shot | 0.413 | 0.306 | 0.074 | 0.278 | 0.081 | 0.040 |
| clip-vit-large-patch14 | attribute heads (structured query) | 0.467 | 0.222 | 0.089 | 0.324 | 0.078 | 0.057 |
| clip-vit-large-patch14 | adapter (text query) | 0.497 | 0.377 | 0.117 | 0.401 | 0.151 | 0.083 |
| siglip-base-patch16-224 | zero-shot | 0.518 | 0.456 | 0.213 | 0.292 | 0.201 | 0.097 |
| siglip-base-patch16-224 | attribute heads (structured query) | 0.582 | 0.392 | 0.213 | 0.316 | 0.165 | 0.115 |
| siglip-base-patch16-224 | adapter (text query) | 0.543 | 0.427 | 0.211 | 0.394 | 0.236 | 0.130 |
