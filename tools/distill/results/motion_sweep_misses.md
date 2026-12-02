## The sweep's misses, after training on them: teacher against student in motion

376 sentences, 8 draws of noise each, the same draws for both encoders. *Effect* is the distance of a sentence's motion from the teacher's "A person walks forward.", in units of the spread between draws; *gap* is the same distance between the student's and the teacher's motion for one sentence.

- correlation of effect size, teacher against student, over all sentences: **0.895**
- sentences where the teacher's effect is 1.0 or more: 230; student's effect points the same way (cosine of the two effects) on average **0.93**, worst 0.29; its size is 1.00 of the teacher's (median), from 0.12 to 2.44
- gap between the two encoders' motion: median **0.38**, 90th percentile 1.10, against a median teacher effect of 1.18
- the base sentence itself: gap 0.06

### where the student is furthest from the teacher

| sentence | effect T | effect S | same way | gap | speed m/s T / S | hip height T / S | head forward T / S | hand height T / S | hand spread T / S | stride T / S |
|---|---|---|---|---|---|---|---|---|---|---|
| A coleslaw walks forward. | 0.44 | 4.09 | 0.19 | 4.03 | 0.30 / 0.44 | 0.95 / 0.47 | 0.05 / 0.47 | 0.05 / 0.03 | 0.62 / 0.38 | 0.16 / 0.16 |
| A person eliminatings forward. | 3.88 | 2.61 | 0.38 | 3.76 | 0.13 / 0.02 | 0.62 / 0.88 | 0.23 / 0.39 | 0.04 / 0.20 | 0.43 / 0.41 | 0.09 / 0.02 |
| A person wees forward. | 1.87 | 4.56 | 0.69 | 3.53 | 0.05 / 0.11 | 0.95 / 0.79 | 0.08 / 0.27 | 0.08 / 0.04 | 0.25 / 0.34 | 0.05 / 0.13 |
| A person thees forward. | 3.43 | 1.11 | 0.37 | 3.19 | 0.04 / 0.02 | 0.93 / 0.94 | 0.17 / 0.03 | 0.08 / 0.14 | 0.52 / 0.56 | 0.07 / 0.02 |
| A person firings forward. | 2.97 | 2.05 | 0.66 | 2.24 | 0.01 / 0.02 | 0.88 / 0.88 | 0.20 / 0.32 | 0.56 / 0.07 | 0.13 / 0.53 | 0.01 / 0.02 |
| A person walks forward coleslaw. | 0.82 | 2.74 | 0.72 | 2.23 | 0.29 / 0.35 | 0.90 / 0.58 | 0.05 / 0.18 | 0.15 / 0.24 | 0.45 / 0.45 | 0.13 / 0.15 |
| spider walk | 3.92 | 4.88 | 0.90 | 2.22 | 0.46 / 0.56 | 0.60 / 0.71 | 0.51 / 0.59 | -0.00 / -0.36 | 0.82 / 0.66 | 0.11 / 0.13 |
| A person walks forward like a potty. | 4.73 | 2.91 | 0.94 | 2.20 | 0.24 / 0.34 | 0.83 / 0.85 | 0.23 / 0.16 | 0.02 / 0.05 | 0.52 / 0.60 | 0.16 / 0.17 |
| A cask walks forward. | 4.27 | 2.36 | 0.95 | 2.17 | 0.40 / 0.78 | 0.52 / 0.78 | 0.51 / 0.33 | 0.08 / 0.20 | 0.44 / 0.42 | 0.14 / 0.18 |
| A person walks forward thief. | 0.08 | 2.11 | -0.31 | 2.13 | 0.48 / 0.34 | 0.94 / 0.87 | 0.01 / 0.38 | 0.00 / 0.12 | 0.56 / 0.47 | 0.17 / 0.16 |
| A person ahems forward. | 2.19 | 1.51 | 0.57 | 1.81 | 0.02 / 0.01 | 0.95 / 0.95 | 0.07 / -0.01 | 0.10 / 0.17 | 0.47 / 0.46 | 0.05 / 0.01 |
| A besom walks forward. | 2.37 | 0.99 | 0.79 | 1.70 | 0.59 / 0.64 | 0.93 / 0.92 | 0.39 / 0.16 | -0.02 / 0.03 | 0.30 / 0.47 | 0.18 / 0.22 |
| A person invitings forward. | 1.79 | 1.29 | 0.45 | 1.67 | 0.03 / 0.01 | 0.94 / 0.95 | 0.01 / -0.00 | 0.05 / 0.07 | 0.44 / 0.53 | 0.05 / 0.01 |
| A person circumcisings forward. | 1.10 | 2.07 | 0.62 | 1.63 | 0.03 / 0.04 | 0.94 / 0.92 | 0.02 / 0.26 | 0.19 / 0.08 | 0.40 / 0.32 | 0.02 / 0.04 |
| storming | 2.53 | 1.62 | 0.78 | 1.61 | 0.02 / 0.01 | 0.93 / 0.91 | -0.00 / 0.12 | 0.44 / 0.19 | 0.62 / 0.69 | 0.02 / 0.03 |
