## Labels of other shapes, unseen: teacher against student in motion

49 sentences, 8 draws of noise each, the same draws for both encoders. *Effect* is the distance of a sentence's motion from the teacher's "A person walks forward.", in units of the spread between draws; *gap* is the same distance between the student's and the teacher's motion for one sentence.

- correlation of effect size, teacher against student, over all sentences: **0.896**
- sentences where the teacher's effect is 1.0 or more: 22; student's effect points the same way (cosine of the two effects) on average **0.94**, worst 0.75; its size is 0.98 of the teacher's (median), from 0.40 to 1.23
- gap between the two encoders' motion: median **0.24**, 90th percentile 0.87, against a median teacher effect of 0.88
- the base sentence itself: gap 0.07

### where the student is furthest from the teacher

| sentence | effect T | effect S | same way | gap | speed m/s T / S | hip height T / S | head forward T / S | hand height T / S | hand spread T / S | stride T / S |
|---|---|---|---|---|---|---|---|---|---|---|
| charging backward | 0.84 | 2.31 | 0.79 | 1.73 | 0.32 / 0.17 | 0.94 / 0.90 | 0.04 / 0.06 | 0.10 / 0.49 | 0.48 / 0.31 | 0.08 / 0.05 |
| skate to the left | 3.89 | 3.86 | 0.91 | 1.62 | 0.58 / 0.53 | 0.93 / 0.94 | 0.09 / 0.02 | 0.17 / 0.18 | 0.78 / 0.69 | 0.06 / 0.03 |
| slow wizard walk | 1.39 | 0.63 | 0.75 | 1.00 | 0.46 / 0.39 | 0.92 / 0.93 | -0.00 / -0.00 | 0.08 / 0.09 | 0.60 / 0.52 | 0.14 / 0.15 |
| skating backward | 1.31 | 1.56 | 0.77 | 1.00 | 1.34 / 0.76 | 0.93 / 0.93 | 0.13 / 0.06 | 0.06 / 0.03 | 0.60 / 0.59 | 0.18 / 0.14 |
| slow tightrope walker walk | 2.49 | 1.87 | 0.95 | 0.92 | 0.36 / 0.56 | 1.00 / 1.02 | 0.12 / 0.08 | 0.14 / 0.15 | 0.78 / 0.84 | 0.11 / 0.13 |
| slow butler walk | 1.17 | 0.47 | 0.80 | 0.84 | 0.23 / 0.30 | 0.95 / 0.95 | 0.04 / 0.04 | 0.03 / 0.01 | 0.61 / 0.54 | 0.11 / 0.14 |
| slow fashion model walk | 2.13 | 2.61 | 0.98 | 0.67 | 0.69 / 0.65 | 0.93 / 0.92 | -0.06 / -0.08 | 0.13 / 0.21 | 0.55 / 0.55 | 0.21 / 0.21 |
| charge to the left | 2.41 | 2.16 | 0.97 | 0.65 | 0.12 / 0.10 | 0.90 / 0.90 | 0.09 / 0.11 | 0.52 / 0.40 | 0.35 / 0.39 | 0.04 / 0.05 |
| slow robot walk | 1.20 | 0.66 | 0.93 | 0.63 | 0.34 / 0.33 | 0.95 / 0.95 | 0.01 / -0.00 | 0.17 / 0.09 | 0.56 / 0.56 | 0.14 / 0.13 |
| slow drunk woman walk | 1.78 | 2.16 | 0.97 | 0.62 | 0.26 / 0.39 | 0.93 / 0.93 | 0.01 / 0.05 | 0.02 / 0.03 | 0.56 / 0.55 | 0.16 / 0.17 |
| slow lizard walk | 0.97 | 1.40 | 0.93 | 0.61 | 0.32 / 0.41 | 0.94 / 0.94 | -0.02 / 0.01 | 0.10 / 0.16 | 0.58 / 0.53 | 0.12 / 0.08 |
| hiker walk backward | 0.85 | 0.46 | 0.83 | 0.53 | 1.56 / 1.20 | 0.92 / 0.93 | 0.09 / 0.04 | 0.04 / 0.01 | 0.59 / 0.58 | 0.20 / 0.19 |
| arrogant walk backward | 0.87 | 1.20 | 0.92 | 0.53 | 1.51 / 1.81 | 0.92 / 0.91 | 0.06 / 0.10 | 0.02 / 0.04 | 0.61 / 0.64 | 0.22 / 0.21 |
| slow gladiator walk | 1.09 | 0.68 | 0.94 | 0.50 | 0.56 / 0.57 | 0.92 / 0.93 | 0.06 / 0.05 | 0.21 / 0.11 | 0.50 / 0.49 | 0.19 / 0.18 |
| tightrope walker walk backward | 1.40 | 1.58 | 0.95 | 0.49 | 1.60 / 1.43 | 0.92 / 0.92 | -0.04 / -0.08 | 0.13 / 0.17 | 0.55 / 0.55 | 0.21 / 0.21 |
