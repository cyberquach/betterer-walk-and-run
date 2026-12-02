## New words and labels: teacher against student in motion

142 sentences, 8 draws of noise each, the same draws for both encoders. *Effect* is the distance of a sentence's motion from the teacher's "A person walks forward.", in units of the spread between draws; *gap* is the same distance between the student's and the teacher's motion for one sentence.

- correlation of effect size, teacher against student, over all sentences: **0.959**
- sentences where the teacher's effect is 1.0 or more: 79; student's effect points the same way (cosine of the two effects) on average **0.93**, worst 0.46; its size is 1.00 of the teacher's (median), from 0.34 to 1.85
- gap between the two encoders' motion: median **0.32**, 90th percentile 0.97, against a median teacher effect of 1.30
- the base sentence itself: gap 0.05

### where the student is furthest from the teacher

| sentence | effect T | effect S | same way | gap | speed m/s T / S | hip height T / S | head forward T / S | hand height T / S | hand spread T / S | stride T / S |
|---|---|---|---|---|---|---|---|---|---|---|
| A person lowliests forward. | 6.12 | 2.97 | 0.46 | 5.45 | 0.07 / 0.02 | 0.93 / 0.88 | 0.24 / 0.45 | -0.14 / -0.08 | 0.50 / 0.50 | 0.08 / 0.01 |
| A person wormys forward. | 7.86 | 4.44 | 0.81 | 5.01 | 0.43 / 0.22 | 0.38 / 0.76 | 0.68 / 0.54 | -0.36 / -0.11 | 0.38 / 0.53 | 0.14 / 0.08 |
| A person walks forward like a baseness. | 0.67 | 4.85 | 0.55 | 4.52 | 0.61 / 0.95 | 0.88 / 0.62 | 0.04 / 0.54 | 0.04 / -0.02 | 0.62 / 0.43 | 0.18 / 0.18 |
| A person scuttles sideways like a crab. | 2.76 | 5.11 | 0.65 | 3.92 | 0.44 / 0.24 | 0.84 / 0.47 | 0.17 / 0.41 | 0.42 / 0.14 | 0.77 / 0.70 | 0.07 / 0.11 |
| A person sequoias forward. | 0.99 | 1.93 | 0.32 | 1.87 | 0.13 / 1.28 | 0.92 / 0.83 | -0.00 / 0.22 | 0.14 / 0.28 | 0.78 / 0.41 | 0.08 / 0.16 |
| A person alderwomans forward. | 2.58 | 1.35 | 0.72 | 1.85 | 0.60 / 0.42 | 0.88 / 0.92 | 0.06 / -0.05 | 0.30 / 0.14 | 0.68 / 0.75 | 0.19 / 0.15 |
| A person lies face down and then stands up. | 8.79 | 8.70 | 0.98 | 1.66 | 0.05 / 0.03 | 0.40 / 0.32 | 0.55 / 0.61 | -0.13 / -0.15 | 0.64 / 0.61 | 0.37 / 0.34 |
| A person walks forward like a sterna. | 0.41 | 1.72 | 0.28 | 1.65 | 0.65 / 1.53 | 0.94 / 0.90 | 0.08 / 0.06 | 0.03 / 0.48 | 0.64 / 0.39 | 0.19 / 0.21 |
| A spectacles walks forward. | 1.64 | 0.55 | 0.77 | 1.26 | 1.11 / 0.67 | 0.91 / 0.92 | 0.06 / 0.09 | 0.50 / 0.11 | 0.34 / 0.53 | 0.18 / 0.19 |
| crab walk to the left | 2.73 | 2.17 | 0.91 | 1.17 | 1.63 / 1.69 | 0.90 / 0.91 | 0.09 / 0.08 | 0.26 / 0.15 | 0.77 / 0.61 | 0.08 / 0.09 |
| skating | 2.27 | 1.88 | 0.88 | 1.10 | 0.19 / 0.08 | 0.94 / 0.94 | 0.04 / 0.08 | 0.21 / 0.18 | 0.71 / 0.51 | 0.10 / 0.11 |
| A person walks forward vanquishing. | 1.30 | 1.09 | 0.66 | 1.00 | 1.12 / 0.58 | 0.92 / 0.92 | 0.05 / -0.02 | 0.34 / 0.14 | 0.42 / 0.61 | 0.18 / 0.17 |
| A person walks forward like a blink. | 1.33 | 1.53 | 0.78 | 0.98 | 1.13 / 0.90 | 0.93 / 0.92 | 0.19 / 0.09 | 0.21 / 0.45 | 0.42 / 0.35 | 0.17 / 0.19 |
| A prisoner shuffles forward in chains. | 1.46 | 0.73 | 0.81 | 0.97 | 0.40 / 0.43 | 0.93 / 0.94 | 0.18 / 0.11 | 0.02 / 0.03 | 0.39 / 0.46 | 0.13 / 0.14 |
| A person primness forward. | 1.50 | 1.02 | 0.77 | 0.97 | 0.01 / 0.01 | 0.94 / 0.95 | 0.25 / 0.06 | 0.01 / 0.00 | 0.61 / 0.57 | 0.00 / 0.01 |
