## Held-out set: teacher against student in motion

231 sentences, 8 draws of noise each, the same draws for both encoders. *Effect* is the distance of a sentence's motion from the teacher's "A person walks forward.", in units of the spread between draws; *gap* is the same distance between the student's and the teacher's motion for one sentence.

- correlation of effect size, teacher against student, over all sentences: **0.980**
- sentences where the teacher's effect is 1.0 or more: 146; student's effect points the same way (cosine of the two effects) on average **0.97**, worst 0.48; its size is 1.00 of the teacher's (median), from 0.26 to 2.06
- gap between the two encoders' motion: median **0.29**, 90th percentile 0.78, against a median teacher effect of 1.26
- the base sentence itself: gap 0.05

### where the student is furthest from the teacher

| sentence | effect T | effect S | same way | gap | speed m/s T / S | hip height T / S | head forward T / S | hand height T / S | hand spread T / S | stride T / S |
|---|---|---|---|---|---|---|---|---|---|---|
| A person walks forward gleans. | 3.10 | 0.80 | 0.88 | 2.42 | 0.24 / 0.26 | 0.91 / 0.93 | 0.19 / 0.09 | 0.01 / 0.04 | 0.53 / 0.52 | 0.18 / 0.14 |
| Calorific inscrutably tarnish. | 1.96 | 2.46 | 0.54 | 2.16 | 0.01 / 0.01 | 0.94 / 0.91 | -0.02 / 0.31 | 0.46 / 0.29 | 0.17 / 0.27 | 0.01 / 0.01 |
| An alpaca person sneaks to the left. | 1.13 | 2.20 | 0.48 | 1.92 | 0.35 / 0.13 | 0.94 / 0.87 | 0.06 / 0.32 | 0.09 / 0.14 | 0.55 / 0.49 | 0.06 / 0.05 |
| A person palindromes forward. | 0.47 | 1.73 | 0.27 | 1.67 | 0.58 / 1.01 | 0.94 / 0.91 | -0.00 / 0.10 | 0.04 / 0.50 | 0.64 / 0.32 | 0.17 / 0.19 |
| A person stretchers walks to the left. | 1.96 | 2.47 | 0.81 | 1.46 | 0.73 / 1.36 | 0.90 / 0.88 | -0.04 / 0.14 | 0.33 / 0.42 | 0.92 / 0.46 | 0.07 / 0.09 |
| Pearling pendents motorcycled. | 2.28 | 3.23 | 0.93 | 1.40 | 1.50 / 0.30 | 1.00 / 0.97 | 0.30 / 0.43 | 0.06 / -0.00 | 0.58 / 0.52 | 0.08 / 0.03 |
| A person pentagons forward. | 1.10 | 2.27 | 0.91 | 1.34 | 0.38 / 0.41 | 0.91 / 0.86 | 0.23 / 0.35 | 0.01 / 0.06 | 0.59 / 0.59 | 0.11 / 0.13 |
| A guy runs and jumps. | 2.24 | 3.22 | 0.95 | 1.32 | 0.78 / 1.72 | 0.95 / 1.00 | 0.13 / 0.15 | 0.15 / 0.10 | 0.65 / 0.61 | 0.16 / 0.22 |
| A person marches forward gunpowder. | 1.77 | 2.67 | 0.93 | 1.22 | 0.62 / 0.34 | 0.92 / 0.91 | 0.14 / 0.28 | 0.37 / 0.37 | 0.20 / 0.15 | 0.15 / 0.11 |
| A person is walking forward like a marching soldier. | 0.74 | 1.45 | 0.57 | 1.19 | 1.44 / 1.59 | 0.93 / 0.91 | 0.10 / 0.09 | 0.06 / 0.40 | 0.56 / 0.39 | 0.23 / 0.22 |
| A detective jumps counterclockwise in a circle with their back bent, then falls over. | 3.65 | 3.22 | 0.95 | 1.19 | 0.33 / 0.45 | 0.85 / 0.88 | 0.34 / 0.38 | 0.10 / 0.10 | 0.63 / 0.55 | 0.16 / 0.12 |
| A theatrical person walks forward. | 1.48 | 0.43 | 0.80 | 1.16 | 0.47 / 0.32 | 0.91 / 0.93 | -0.07 / -0.03 | 0.18 / 0.02 | 0.68 / 0.62 | 0.18 / 0.17 |
| A person falls on their back leaning to the right. | 12.48 | 12.56 | 1.00 | 1.11 | 0.63 / 0.58 | 0.30 / 0.29 | -0.47 / -0.50 | 0.05 / 0.04 | 0.76 / 0.86 | 0.34 / 0.29 |
| A person travels one step forward down a steep slope. | 2.66 | 3.46 | 0.97 | 1.05 | 0.13 / 0.10 | 1.63 / 1.82 | 0.12 / 0.16 | 0.11 / 0.05 | 0.67 / 0.65 | 0.13 / 0.19 |
| A person squats down holding their right arm. | 6.35 | 5.58 | 0.99 | 1.04 | 0.02 / 0.03 | 0.70 / 0.68 | 0.61 / 0.58 | -0.25 / -0.20 | 0.33 / 0.35 | 0.02 / 0.01 |
