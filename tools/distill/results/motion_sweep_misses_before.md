## Sweep misses: teacher against student in motion

376 sentences, 8 draws of noise each, the same draws for both encoders. *Effect* is the distance of a sentence's motion from the teacher's "A person walks forward.", in units of the spread between draws; *gap* is the same distance between the student's and the teacher's motion for one sentence.

- correlation of effect size, teacher against student, over all sentences: **0.216**
- sentences where the teacher's effect is 1.0 or more: 230; student's effect points the same way (cosine of the two effects) on average **0.57**, worst -0.55; its size is 0.63 of the teacher's (median), from 0.03 to 2.84
- gap between the two encoders' motion: median **0.96**, 90th percentile 2.40, against a median teacher effect of 1.18
- the base sentence itself: gap 0.05

### where the student is furthest from the teacher

| sentence | effect T | effect S | same way | gap | speed m/s T / S | hip height T / S | head forward T / S | hand height T / S | hand spread T / S | stride T / S |
|---|---|---|---|---|---|---|---|---|---|---|
| A prone walks forward. | 8.18 | 0.26 | -0.06 | 8.20 | 0.22 / 0.48 | 0.17 / 0.94 | 0.70 / -0.00 | -0.14 / 0.02 | 0.44 / 0.62 | 0.14 / 0.18 |
| A person walks forward prone. | 8.10 | 0.42 | 0.17 | 8.04 | 0.27 / 0.59 | 0.17 / 0.94 | 0.71 / 0.11 | -0.14 / 0.01 | 0.42 / 0.59 | 0.13 / 0.17 |
| A person walks forward potty. | 5.99 | 0.40 | -0.04 | 6.02 | 0.22 / 0.36 | 0.75 / 0.94 | 0.22 / -0.02 | 0.00 / 0.03 | 0.46 / 0.61 | 0.16 / 0.15 |
| A person shats forward. | 6.47 | 2.17 | 0.46 | 5.79 | 0.17 / 0.06 | 0.63 / 0.86 | 0.26 / 0.14 | -0.01 / 0.27 | 0.43 / 0.63 | 0.09 / 0.07 |
| A person walks forward like a mammals. | 0.16 | 5.34 | -0.12 | 5.37 | 0.43 / 0.59 | 0.94 / 0.48 | 0.00 / 0.64 | 0.01 / -0.36 | 0.56 / 0.50 | 0.17 / 0.12 |
| A person walks forward like a newt. | 4.85 | 0.25 | 0.14 | 4.82 | 0.39 / 0.53 | 0.40 / 0.94 | 0.46 / 0.01 | 0.01 / 0.01 | 0.49 / 0.58 | 0.13 / 0.19 |
| A person walks forward like a potty. | 4.73 | 0.32 | 0.05 | 4.72 | 0.24 / 0.41 | 0.83 / 0.94 | 0.23 / -0.02 | 0.02 / 0.03 | 0.52 / 0.61 | 0.16 / 0.17 |
| A person walks forward urbane. | 1.70 | 4.82 | 0.30 | 4.61 | 0.68 / 0.29 | 0.91 / 0.81 | -0.05 / 0.29 | 0.29 / -0.04 | 0.67 / 0.52 | 0.18 / 0.15 |
| gymnast walk | 4.70 | 1.21 | 0.30 | 4.48 | 0.45 / 0.37 | 1.06 / 0.94 | -0.07 / -0.05 | -0.34 / 0.10 | 0.62 / 0.68 | 0.14 / 0.18 |
| A person shits forward. | 4.99 | 2.03 | 0.48 | 4.39 | 0.11 / 0.09 | 0.60 / 0.87 | 0.36 / 0.11 | -0.04 / 0.26 | 0.46 / 0.60 | 0.05 / 0.07 |
| A person netbooks forward. | 0.98 | 3.80 | 0.03 | 3.90 | 0.02 / 0.00 | 0.95 / 0.54 | 0.07 / -0.15 | 0.03 / 0.26 | 0.54 / 0.27 | 0.02 / 0.01 |
| spider walk | 3.92 | 0.79 | 0.35 | 3.72 | 0.46 / 0.57 | 0.60 / 0.93 | 0.51 / 0.05 | -0.00 / 0.10 | 0.82 / 0.57 | 0.11 / 0.13 |
| A person eliminatings forward. | 3.88 | 0.44 | 0.45 | 3.70 | 0.13 / 1.38 | 0.62 / 0.93 | 0.23 / 0.04 | 0.04 / 0.02 | 0.43 / 0.57 | 0.09 / 0.19 |
| A person walks forward like a pheasant. | 3.81 | 0.41 | 0.37 | 3.67 | 0.51 / 0.84 | 0.57 / 0.94 | 0.01 / -0.01 | 0.43 / 0.02 | 0.23 / 0.59 | 0.13 / 0.20 |
| A person printers forward. | 0.72 | 3.56 | -0.04 | 3.66 | 1.76 / 0.00 | 0.93 / 0.54 | 0.08 / -0.15 | 0.06 / 0.28 | 0.57 / 0.30 | 0.18 / 0.00 |
