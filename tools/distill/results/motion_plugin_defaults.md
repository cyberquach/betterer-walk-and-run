## The plugin's own sentences: teacher against student in motion

20 sentences, 8 draws of noise each, the same draws for both encoders. *Effect* is the distance of a sentence's motion from the teacher's "A person walks forward.", in units of the spread between draws; *gap* is the same distance between the student's and the teacher's motion for one sentence.

- correlation of effect size, teacher against student, over all sentences: **0.996**
- sentences where the teacher's effect is 1.0 or more: 18; student's effect points the same way (cosine of the two effects) on average **0.99**, worst 0.79; its size is 0.99 of the teacher's (median), from 0.87 to 1.07
- gap between the two encoders' motion: median **0.18**, 90th percentile 0.56, against a median teacher effect of 2.96
- the base sentence itself: gap 0.08

### where the student is furthest from the teacher

| sentence | effect T | effect S | same way | gap | speed m/s T / S | hip height T / S | head forward T / S | hand height T / S | hand spread T / S | stride T / S |
|---|---|---|---|---|---|---|---|---|---|---|
| A person crouches low and still with their knees bent, watching ahead. | 5.26 | 5.39 | 0.99 | 0.77 | 0.09 / 0.10 | 0.38 / 0.46 | 0.47 / 0.51 | 0.00 / -0.02 | 0.51 / 0.50 | 0.02 / 0.03 |
| A person turns in place with small balanced steps, shifting weight between their feet, then stands comfortably. | 1.17 | 1.02 | 0.79 | 0.72 | 0.06 / 0.04 | 0.95 / 0.95 | 0.00 / -0.00 | 0.06 / -0.01 | 0.49 / 0.50 | 0.04 / 0.04 |
| A person crouched low turns on the spot with small quiet steps. | 4.95 | 5.28 | 1.00 | 0.52 | 0.09 / 0.12 | 0.71 / 0.66 | 0.50 / 0.52 | 0.03 / 0.02 | 0.38 / 0.37 | 0.04 / 0.04 |
| A person in a low crouch creeps backward with quiet steps. | 4.97 | 4.54 | 1.00 | 0.49 | 0.56 / 0.48 | 0.74 / 0.78 | 0.52 / 0.49 | 0.02 / 0.03 | 0.41 / 0.42 | 0.15 / 0.15 |
| A person hurries forward in a low crouch with quick, quiet steps. | 5.23 | 5.37 | 1.00 | 0.40 | 1.28 / 1.07 | 0.73 / 0.69 | 0.54 / 0.55 | -0.01 / -0.01 | 0.35 / 0.38 | 0.20 / 0.19 |
| A person shuffles quickly sideways to their left while facing forward. | 2.50 | 2.55 | 0.99 | 0.27 | 2.89 / 2.95 | 0.93 / 0.93 | 0.06 / 0.09 | 0.08 / 0.06 | 0.57 / 0.57 | 0.09 / 0.09 |
| A person in a low crouch creeps sideways to their right with quiet steps. | 5.56 | 5.51 | 1.00 | 0.25 | 0.64 / 0.57 | 0.55 / 0.53 | 0.50 / 0.49 | 0.02 / 0.02 | 0.53 / 0.54 | 0.05 / 0.05 |
| A person in a low crouch creeps sideways to their left with quiet steps. | 5.73 | 5.65 | 1.00 | 0.24 | 0.52 / 0.46 | 0.56 / 0.54 | 0.52 / 0.51 | -0.02 / -0.02 | 0.55 / 0.54 | 0.04 / 0.04 |
| A person steps sideways to their right while facing forward. | 2.72 | 2.59 | 1.00 | 0.21 | 1.92 / 1.84 | 0.90 / 0.89 | 0.18 / 0.16 | 0.08 / 0.07 | 0.59 / 0.58 | 0.08 / 0.08 |
| A person comes to a natural stop and stands comfortably, breathing softly and subtly shifting their weight. | 1.38 | 1.23 | 1.00 | 0.18 | 0.07 / 0.14 | 0.95 / 0.95 | -0.05 / -0.05 | 0.01 / 0.01 | 0.60 / 0.58 | 0.02 / 0.04 |
| A person sneaks forward in a low crouch with quiet steps. | 3.85 | 3.92 | 1.00 | 0.15 | 0.32 / 0.35 | 0.81 / 0.81 | 0.45 / 0.46 | 0.09 / 0.08 | 0.49 / 0.49 | 0.17 / 0.17 |
| A person steps sideways to their left while facing forward. | 3.06 | 3.02 | 1.00 | 0.14 | 2.08 / 2.05 | 0.90 / 0.90 | 0.20 / 0.19 | 0.10 / 0.10 | 0.53 / 0.54 | 0.09 / 0.09 |
| A person shuffles quickly sideways to their right while facing forward. | 2.38 | 2.36 | 1.00 | 0.13 | 2.88 / 2.95 | 0.93 / 0.93 | 0.07 / 0.08 | 0.07 / 0.06 | 0.57 / 0.56 | 0.09 / 0.09 |
| A person walks backward carefully. | 0.52 | 0.59 | 0.99 | 0.12 | 1.20 / 1.20 | 0.93 / 0.92 | 0.07 / 0.09 | 0.02 / 0.02 | 0.58 / 0.58 | 0.19 / 0.19 |
| A person walks forwards slightly leaning forwards. | 1.67 | 1.67 | 1.00 | 0.10 | 0.64 / 0.58 | 0.93 / 0.93 | 0.30 / 0.30 | 0.01 / 0.01 | 0.56 / 0.56 | 0.19 / 0.18 |
