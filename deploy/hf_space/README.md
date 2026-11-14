---
title: gridfail
emoji: ⚡
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: apache-2.0
---
# gridfail prediction API

Predicts, for one site, when the next grid failure starts and how long it lasts, from that site's own availability records.
Docs at `/docs`. Records are kept only while this Space runs (the database lives in the container); delete a site with
`DELETE /v1/sites/{id}`. Model: `gridfail-survival-v0` (see the model card in the repository).
