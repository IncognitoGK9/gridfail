# Model card: gridfail-survival-v0

**What it is.** A discrete-time hazard network (two heads: time to the next grid failure from an up state, remaining length of an outage from a down state) that corrects a time-of-day prior. Input: the last 48 h of 30-minute availability with an observed mask, the local hour and weekday, the current state and elapsed outage time, eight outage-history summaries and a learned eight-number site embedding. No weather input in v0.

**Trained on.** Real availability records: all eligible sites of Uttar Pradesh (ESMI, 2014-2019) and Sierra Leone (GridWatch, 2023-2024) and a random 300 of the eligible Accra sites (GridWatch, 2018-2023), each up to the start of its last six months. Four epochs, fixed. Counts are in the weights file metadata.

**How it adapts.** Under 7 days of records: pooled priors and the mean site embedding (`zero-shot`). From 7 days: the site's own tables from up to its last 30 days, mixed with the pooled tables with weight N/(N+14), and only the site embedding fitted (`adapted-7d`, `adapted-30d`).

**What it has not seen.** Other countries and grids; feeders of clinics, schools or towers (the training sensors are household and small-business sockets); scheduled load-shedding regimes; records after 2024.

**Known behaviour (paper, Tables II-IV).** It beats time-of-day climatology where supply follows a daily rhythm (regular Uttar Pradesh sites: median Brier skill score 0.16 at 6 h) and adds little elsewhere (about 0.05 at irregular sites, 0.01 in Accra). With no site records it can be worse than the site's own climatology; about 30 days of records recover nine tenths of full-history skill on held-out districts of Uttar Pradesh. Use `/v1/sites/{id}/evaluate` after 14 days to see whether it helps at your site.

**Approximations in the API.** `p_up` follows one failure-and-restoration cycle and ignores a second failure; the restoration part uses the site's own restoration table.

**Licence.** Code Apache-2.0. The weights derive from CC0 (ESMI) and CC BY-NC 4.0 (GridWatch) data: non-commercial use of the weights is the safe reading until the licence question is settled.
