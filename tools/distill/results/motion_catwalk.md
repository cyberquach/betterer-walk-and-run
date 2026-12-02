## Catwalk sentences: teacher against student in motion

24 sentences, 8 draws of noise each, the same draws for both encoders. *Effect* is the distance of a sentence's motion from the teacher's "A person walks forward.", in units of the spread between draws; *gap* is the same distance between the student's and the teacher's motion for one sentence.

- correlation of effect size, teacher against student, over all sentences: **0.924**
- sentences where the teacher's effect is 1.0 or more: 22; student's effect points the same way (cosine of the two effects) on average **0.99**, worst 0.89; its size is 1.02 of the teacher's (median), from 0.56 to 1.22
- gap between the two encoders' motion: median **0.17**, 90th percentile 0.50, against a median teacher effect of 1.87
- the base sentence itself: gap 0.07

### where the student is furthest from the teacher

| sentence | effect T | effect S | same way | gap | speed m/s T / S | hip height T / S | head forward T / S | hand height T / S | hand spread T / S | stride T / S |
|---|---|---|---|---|---|---|---|---|---|---|
| A person runs forward on a catwalk. | 1.89 | 1.31 | 0.89 | 0.95 | 2.18 / 2.12 | 0.93 / 0.93 | 0.12 / 0.04 | 0.13 / 0.18 | 0.52 / 0.45 | 0.18 / 0.17 |
| A person walks backward down a catwalk. | 1.41 | 0.80 | 0.94 | 0.72 | 1.53 / 1.12 | 0.91 / 0.93 | 0.22 / 0.12 | -0.01 / 0.01 | 0.61 / 0.59 | 0.20 / 0.18 |
| A person walks forward like they are on a catwalk. | 1.77 | 2.17 | 0.98 | 0.53 | 0.94 / 0.90 | 0.90 / 0.87 | -0.09 / -0.11 | 0.30 / 0.40 | 0.41 / 0.31 | 0.22 / 0.23 |
| A person walks forward in a catwalk style. | 1.92 | 2.19 | 0.99 | 0.39 | 0.94 / 0.95 | 0.89 / 0.87 | -0.09 / -0.11 | 0.33 / 0.38 | 0.38 / 0.31 | 0.23 / 0.24 |
| A person walks forward like a model on a catwalk. | 1.79 | 1.52 | 0.99 | 0.39 | 0.94 / 0.87 | 0.90 / 0.91 | -0.10 / -0.08 | 0.42 / 0.29 | 0.53 / 0.53 | 0.23 / 0.22 |
| A person does a confident catwalk. | 2.09 | 2.38 | 0.99 | 0.39 | 0.94 / 0.95 | 0.87 / 0.87 | -0.11 / -0.12 | 0.37 / 0.41 | 0.31 / 0.26 | 0.22 / 0.23 |
| A person performs a catwalk walk, swaying their hips. | 1.57 | 1.75 | 0.98 | 0.37 | 0.95 / 0.92 | 0.91 / 0.89 | -0.05 / -0.06 | 0.18 / 0.22 | 0.53 / 0.45 | 0.19 / 0.20 |
| A person walks forward on a catwalk. | 1.48 | 1.27 | 0.98 | 0.37 | 0.87 / 0.74 | 0.92 / 0.92 | -0.08 / -0.07 | 0.25 / 0.21 | 0.45 / 0.50 | 0.20 / 0.20 |
| A person does a slow catwalk forward. | 1.85 | 2.00 | 0.99 | 0.32 | 0.67 / 0.76 | 0.90 / 0.89 | -0.09 / -0.10 | 0.33 / 0.37 | 0.49 / 0.43 | 0.21 / 0.23 |
| A catwalk model walks forward. | 1.26 | 1.34 | 0.99 | 0.21 | 0.70 / 0.68 | 0.93 / 0.92 | -0.06 / -0.07 | 0.13 / 0.17 | 0.53 / 0.52 | 0.22 / 0.21 |
| catwalk | 2.35 | 2.41 | 1.00 | 0.21 | 0.80 / 0.85 | 0.88 / 0.87 | -0.12 / -0.13 | 0.40 / 0.42 | 0.29 / 0.29 | 0.23 / 0.22 |
| A person is catwalking forward. | 2.34 | 2.33 | 1.00 | 0.17 | 1.21 / 1.11 | 0.86 / 0.85 | -0.10 / -0.10 | 0.41 / 0.42 | 0.28 / 0.28 | 0.22 / 0.22 |
| A person sneaks forward on a catwalk. | 3.45 | 3.39 | 1.00 | 0.16 | 0.47 / 0.49 | 0.83 / 0.84 | 0.41 / 0.41 | 0.11 / 0.09 | 0.67 / 0.66 | 0.21 / 0.22 |
| A woman walks down the catwalk. | 1.93 | 1.90 | 1.00 | 0.15 | 0.77 / 0.80 | 0.93 / 0.92 | -0.09 / -0.09 | 0.17 / 0.17 | 0.50 / 0.49 | 0.24 / 0.24 |
| A woman catwalks forward elegantly. | 1.87 | 1.92 | 1.00 | 0.15 | 0.69 / 0.65 | 0.91 / 0.90 | -0.07 / -0.07 | 0.08 / 0.09 | 0.57 / 0.59 | 0.25 / 0.25 |
