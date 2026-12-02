## Held-out set: teacher against student in motion

231 sentences, 8 draws of noise each, the same draws for both encoders. *Effect* is the distance of a sentence's motion from the teacher's "A person walks forward.", in units of the spread between draws; *gap* is the same distance between the student's and the teacher's motion for one sentence.

- correlation of effect size, teacher against student, over all sentences: **0.889**
- sentences where the teacher's effect is 1.0 or more: 146; student's effect points the same way (cosine of the two effects) on average **0.91**, worst -0.10; its size is 1.00 of the teacher's (median), from 0.04 to 2.43
- gap between the two encoders' motion: median **0.44**, 90th percentile 1.32, against a median teacher effect of 1.26
- the base sentence itself: gap 0.04

### where the student is furthest from the teacher

| sentence | effect T | effect S | same way | gap | speed m/s T / S | hip height T / S | head forward T / S | hand height T / S | hand spread T / S | stride T / S |
|---|---|---|---|---|---|---|---|---|---|---|
| A person is walking forward about to collapse. | 0.85 | 6.66 | 0.52 | 6.26 | 0.18 / 0.25 | 0.93 / 0.75 | 0.05 / 0.16 | -0.01 / 0.01 | 0.51 / 0.50 | 0.10 / 0.23 |
| A person is walking forward close to the ground. | 5.61 | 0.47 | 0.35 | 5.46 | 0.71 / 0.49 | 0.54 / 0.94 | 0.55 / 0.09 | -0.12 / -0.01 | 0.54 / 0.47 | 0.16 / 0.16 |
| A person walks forward close to the ground. | 5.35 | 0.35 | 0.06 | 5.35 | 0.51 / 0.34 | 0.52 / 0.94 | 0.51 / 0.04 | -0.05 / 0.00 | 0.51 / 0.49 | 0.16 / 0.16 |
| A person walks forward gleans. | 3.10 | 0.12 | -0.07 | 3.11 | 0.24 / 0.48 | 0.91 / 0.94 | 0.19 / 0.00 | 0.01 / 0.00 | 0.53 / 0.56 | 0.18 / 0.17 |
| A kookaburras person walks in a circle. | 0.52 | 2.54 | 0.62 | 2.26 | 0.70 / 0.50 | 0.94 / 0.87 | 0.07 / 0.31 | 0.05 / 0.24 | 0.52 / 0.36 | 0.21 / 0.16 |
| An alpaca person sneaks to the left. | 1.13 | 2.74 | 0.60 | 2.25 | 0.35 / 0.38 | 0.94 / 0.84 | 0.06 / 0.34 | 0.09 / 0.13 | 0.55 / 0.49 | 0.06 / 0.06 |
| A person insurgences. | 2.10 | 2.02 | 0.42 | 2.21 | 0.10 / 0.11 | 0.94 / 0.90 | 0.06 / 0.10 | 0.18 / 0.52 | 0.73 / 0.35 | 0.03 / 0.03 |
| Calorific inscrutably tarnish. | 1.96 | 2.38 | 0.55 | 2.10 | 0.01 / 0.01 | 0.94 / 0.91 | -0.02 / 0.30 | 0.46 / 0.30 | 0.17 / 0.31 | 0.01 / 0.01 |
| A person is treading forward. | 0.37 | 1.95 | -0.17 | 2.04 | 1.30 / 0.01 | 0.94 / 0.94 | 0.04 / 0.35 | 0.01 / -0.01 | 0.55 / 0.56 | 0.19 / 0.01 |
| A woman walks up some steps like a chimpanzee. | 1.17 | 2.11 | 0.55 | 1.76 | 0.50 / 0.57 | 0.99 / 1.40 | 0.03 / 0.02 | 0.10 / 0.10 | 0.83 / 0.76 | 0.14 / 0.16 |
| A sumo wrestler walks forward. | 0.63 | 1.75 | 0.19 | 1.74 | 0.40 / 0.67 | 0.93 / 0.91 | -0.03 / 0.07 | 0.06 / 0.52 | 0.72 / 0.30 | 0.17 / 0.21 |
| A sumo wrestler is walking forward. | 0.57 | 1.76 | 0.22 | 1.72 | 0.44 / 1.06 | 0.92 / 0.91 | -0.01 / 0.07 | 0.06 / 0.53 | 0.71 / 0.31 | 0.18 / 0.21 |
| A person marches forward hillbilly. | 0.65 | 1.76 | 0.32 | 1.67 | 0.50 / 1.35 | 0.94 / 0.91 | -0.04 / 0.07 | 0.06 / 0.51 | 0.57 / 0.36 | 0.18 / 0.18 |
| A person pentagons forward. | 1.10 | 2.14 | 0.76 | 1.49 | 0.38 / 0.45 | 0.91 / 0.85 | 0.23 / 0.25 | 0.01 / 0.26 | 0.59 / 0.60 | 0.11 / 0.13 |
| A person yawns and stretches like a hunchback. | 1.87 | 1.03 | 0.61 | 1.48 | 0.01 / 0.02 | 0.94 / 0.94 | -0.06 / 0.05 | 0.31 / 0.04 | 0.38 / 0.60 | 0.01 / 0.03 |
