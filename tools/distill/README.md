# A small text encoder for ARDY

ARDY reads its sentence through LLM2Vec (Llama 3 8B, about 9 GB as shipped, half a minute a sentence on
the CPU).  It reads the 4096 numbers that come out only through two linear layers, 4096 to 1024 each, one in
the root model and one in the body model.  `text_small` is a 29 MB network trained to give those two layers
what LLM2Vec gives them, for sentences about how a body moves.  It has the big encoder's interface exactly
(`input_ids`, `pool_mask` in, `embedding` [1, 4096] out, the same tokenizer and framing), so the plugin and
`tools/bake_prompts.py` run either without knowing which.

## What is in it

- Llama's own tokens: the 49,240 that occur in the corpus keep a row each, every other id hashes to one of
  64 shared rows.  A row is a learned linear projection of Llama's input embedding (4096 to 256) plus a
  correction of its own; export folds the two into one table, stored as int8 with a scale per row.
- Six pre-norm transformer blocks, 256 wide, 4 heads, feed-forward 1024, learned positions, no causal mask.
- The mean over the tokens the big encoder pools, then 256 -> 1024 -> GELU -> 512 -> 4096, plus the teacher's
  mean.  512 directions hold 99.4 % of what the two layers can see.
- Loss: squared error after ARDY's two layers, plus 5 % of the raw error.  21.4 M parameters in training;
  28.9 MB as a graph (float16 matrices), 2.5 ms a sentence on one CPU thread, 1.3 ms on four, 35 ms to load.

## Making it

Run with ARDY's Python (torch, onnx, onnxruntime); everything lands in `build/distill`.

    corpus.py build/distill                       # sentences: train, three held-out sets
    corpus.py build/distill --more train2 --seed 2 --n 300000
    teacher.py build/distill train train2 heldout_sentences heldout_words heldout_dict probes
    vocab.py build/distill --embeddings <LLM2Vec mntp folder>
    holdout.py build/distill                      # marks training sentences that hold a held-out word
    student.py train build/distill --out build/distill/run --train train,train2
    export_student.py build/distill build/distill/run models/text_small
    probe_motion.py sentences.txt embeddings.npy motion_dir      # ARDY, 8 fixed draws a sentence
    compare_motion.py build/distill/probe <teacher motion> <student motion> --out report.md

`teacher.py` is LLM2Vec in PyTorch on the GPU, bfloat16, both adapters merged, the layers in two halves
swapped on and off a 12 GB card: about 200 sentences a second.  Against the ONNX encoder the plugin uses:
cosine 0.9999, 0.03 % of the variance ARDY sees unexplained, and a motion gap (below) of 0.02.

The corpus is about 560,000 sentences made from word lists (who, how, doing what, which way, then what),
captions in the style ARDY was trained on, and sentences with a word from the dictionary dropped in.  No
dataset was downloaded.

The shipped model was trained with `--all-words --train train,train2,heldout_words`: every word in the
lists seen.  The model the unseen-word figures below come from left those sentences out.  It was then
carried on for "catwalk" (next section).

## Teaching it a word

A word the corpus used in few ways is learned in few ways.  "catwalk" was there as "a catwalk model" and
"like a model on a catwalk" only, and "A person is catwalking forward." or "stands still on a catwalk"
came out wrong.  To teach a word, give it its wordings in the lists in `corpus.py` (as a verb in `LOCO`,
in `PHRASES`, `LOCO_PHRASAL`, `BARE`), then:

    corpus.py build/distill --more catwalk --seed 11 --n 6000 --must catwalk --dict-share 0.03
    teacher.py build/distill catwalk
    vocab.py build/distill --only catwalk
    student.py train build/distill --out build/distill/run5 --init build/distill/run4 --epochs 5 --lr 2e-4 \
        --all-words --train 'train,train2,heldout_words,catwalk*4'
    export_student.py build/distill build/distill/run5 models/text_small

Five short passes over everything, the new sentences counted four times: about four minutes.  On 23
catwalk sentences written by hand and kept out of training (`results/catwalk_test.txt`):

| | before | after |
|---|---|---|
| what ARDY's layers see, explained (R²) | 0.832 | 0.969 |
| motion: gap to the teacher, median / 90 % | 0.52 / 1.21 | 0.25 / 0.59 |
| motion: same way as the teacher (cosine), mean / worst | 0.92 / 0.25 | 0.98 / 0.89 |
| "A person is catwalking forward.": effect, teacher 2.34 | 5.03 | 2.34 |
| "A person stands still on a catwalk.": effect, teacher 0.80 | 3.66 | 0.96 |

Nothing else moved: held-out sentences 0.927, dictionary words 0.743, probes 0.972, as before.  Still off
after: "runs forward on a catwalk" (1.89 against 1.31) and "walks backward down a catwalk" (1.41 against
0.73); `results/motion_catwalk.md` has all of them.

## How close it is

Share of what ARDY's two layers see that the student explains (R²), sentences the student never saw:

| set | n | words unseen | shipped |
|---|---|---|---|
| new sentences from known words | 3000 | 0.927 | 0.930 |
| sentences with a word-list word held out | 1183 | 0.858 | (trained on) |
| sentences with a dictionary word, never seen itself | 1000 | 0.741 | 0.817 |
| the 226 probe sentences (never trained on) | 226 | 0.972 | 0.973 |

In motion, the test that counts: ARDY run on both encoders' vectors with the same eight draws of noise.
*Effect* is how far a sentence's motion is from the teacher's "A person walks forward.", in units of the
spread between draws; *gap* is the student's motion against the teacher's for one sentence.  Two encodings
of the same sentence by the teacher (ONNX and GPU) have a gap of 0.02.

Probe set, shipped model (`results/motion_probes.md` has every sentence):

| family | n | effect, teacher | effect, student | same way (cosine) | gap, mean | gap, worst |
|---|---|---|---|---|---|---|
| crouch / low | 5 | 8.96 | 8.94 | 1.00 | 0.21 | 0.35 |
| stealth | 9 | 3.39 | 3.35 | 1.00 | 0.23 | 0.47 |
| old | 4 | 2.97 | 2.91 | 0.99 | 0.26 | 0.57 |
| elegant / feminine | 7 | 2.16 | 2.08 | 1.00 | 0.23 | 0.57 |
| speed | 9 | 1.73 | 1.76 | 1.00 | 0.15 | 0.31 |
| arm poses | 8 | 1.70 | 1.71 | 0.99 | 0.16 | 0.32 |
| characters | 8 | 1.78 | 1.80 | 1.00 | 0.22 | 0.51 |
| gait oddities | 12 | 1.96 | 1.90 | 1.00 | 0.22 | 0.55 |
| lean | 4 | 1.44 | 1.39 | 1.00 | 0.12 | 0.18 |
| emotion (weak) | 6 | 1.28 | 1.26 | 0.99 | 0.12 | 0.33 |
| neutral in the teacher | 17 | 0.24 | 0.25 | - | 0.07 | 0.18 |
| other actions | 8 | 2.25 | 2.23 | 0.99 | 0.21 | 0.53 |

Over all 226: effect sizes correlate 0.998; gap median 0.13, 90th percentile 0.36, against a median
effect of 1.04.  Words that do nothing in the teacher do nothing in the student.

A harder set of 230 (`build/distill/hard.txt`: words held out of the lists, dictionary words, new
sentences):

| kind | n | effect correlation | same way | gap median | gap 90 % | teacher's median effect |
|---|---|---|---|---|---|---|
| new sentences, shipped | 80 | 0.987 | 0.96 | 0.35 | 0.96 | 1.54 |
| word-list words, never seen in training | 110 | 0.812 | 0.91 | 0.48 | 1.31 | 1.18 |
| the same words, shipped (seen) | 110 | 0.991 | 0.98 | 0.22 | 0.54 | 1.18 |
| dictionary words, shipped (now seen in other sentences) | 40 | 0.755 | 0.93 | 0.44 | 1.35 | 1.19 |

## Where it falls short

- A word or phrase it never saw in training is a guess.  It is usually a guess in the right direction, but
  not always: with "close to the ground" held out, the teacher crouched (hip 0.52 m) and the student walked
  upright (0.94 m); "about to collapse" did the opposite.  Both are right in the shipped model only because
  it was then trained on them.  Anything outside the word lists in `corpus.py` is in this class.
- Words that have nothing to do with movement.  The teacher is not neutral on these ("financially",
  "purple", "blorptly" each move the motion by 1 to 1.6) and the student moves it by a similar amount in a
  somewhat different direction.  Nothing is lost, but the two encoders disagree.
- Even on known words the motion is not identical: the gap is about a tenth of a typical effect, six times
  the gap between two runs of the teacher.  The largest on the probe set: "elegantly" 3.25 against 2.74,
  "while stomping" 1.97 against 1.45, "like a robot" 0.85 against 1.22.
- Sentences are about one person moving.  It was not trained on, or tested with, anything else.

To add words, see "Teaching it a word".

## Looking for misses

`sweep.py` runs 223,530 sentences the student was not trained on through both encoders (every dictionary
word in four plain frames, the words of the lists in frames the generator does not make, and sentences
with game words) and ranks them by the student's distance from the teacher in the space ARDY reads.  The
worst 315 and 60 at random then went through ARDY (`results/motion_sweep_misses.md`).  The distance is a
rough guide only: it correlates 0.43 with the gap in motion.

- The plugin's own 19 sentences are right: gap median 0.19 against effects of about 3
  (`results/motion_plugin_defaults.md`).
- Labels, not sentences.  "thief walk", "elderly walk", "quiet walk", "spider walk", "crab walk",
  "sprinting": the teacher acts on them (a stoop, a crouch, 3.6 m/s) and the student mostly walks plainly.
  The corpus has only some sixty such labels.  Median gap of the worst ninety list sentences 1.03, eleven
  above 2.
- Body words that were only ever dictionary words.  "prone": the teacher lies down (hip 0.17 m), the
  student walks (0.94 m), gap 8.  Likewise "like a newt", "like a pheasant", "vogue", "parries".
- Game words.  "housecarl", "draugr", "jarl", "khajiit", "argonian", "tavern wench"; "with daggers drawn",
  "carrying a body over their shoulder".  The teacher's effects are moderate (1 to 2) and the student's
  differ by about as much: gap median 0.89 over the worst ninety, one above 2.
- Motion from nothing.  For some words the teacher ignores, the student invents a crouch or a stop
  ("like a mammals": hip 0.48 m; "netbooks forward": stands still).
- A dictionary word taken at random: gap median 0.32; 4 of 60 above 1.

## Closing them

`corpus.py` now has the game roles and phrases, sixty animals, the body words and a `labels()` that turns
every word into labels.  `widen.py` writes the training sets: `labels` (22,916), `game` (40,000 generated
sentences around the new words) and `sweep_train` (the sweep's own 219,112 sentences, so every dictionary
word in four frames), and keeps `wide_test` out.  Twelve more passes from the catwalk model:

    widen.py build/distill
    teacher.py build/distill wide_test labels game sweep_train
    vocab.py build/distill --only wide_test labels game sweep_train
    student.py train build/distill --out build/distill/run6 --init build/distill/run5 --epochs 12 --lr 3e-4 \
        --all-words --train 'train,train2,heldout_words,catwalk*4,sweep_train,labels*2,game*2'

The sweep's misses, in motion, before and after being trained on (`results/motion_sweep_misses.md`):

| picked as | n | gap median, before | after | gap above 1, before | after | above 2, before | after |
|---|---|---|---|---|---|---|---|
| worst game sentences | 90 | 0.89 | 0.26 | 38 | 3 | 1 | 0 |
| worst labels and list words | 90 | 1.03 | 0.36 | 48 | 9 | 11 | 1 |
| worst dictionary words | 70 | 1.51 | 0.79 | 52 | 25 | 21 | 5 |
| teacher acts, student did not | 40 | 1.17 | 0.58 | 22 | 6 | 9 | 1 |
| student acted, teacher does not | 25 | 1.36 | 0.32 | 17 | 2 | 6 | 1 |
| at random | 60 | 0.32 | 0.25 | 4 | 2 | 1 | 0 |

"prone" now lies down (effect 8.10 against the teacher's 8.18); "thief walk" 2.33 against 2.24; "sprinting"
1.85 against 1.85; "A housecarl runs forward." 2.20 against 2.13.

Sentences it was not trained on (`results/wide_test.txt`, `results/motion_new_words_unseen.md`):

| | n | R² before | after | gap median, before | after | gap above 1, before | after |
|---|---|---|---|---|---|---|---|
| written by hand around the new words | 44 | | | 0.84 | 0.33 | 18 | 3 |
| labels of list words left out of the labels | 27 | | | 0.45 | 0.43 | 6 | 6 |
| dictionary words left out whole | 70 | | | 0.37 | 0.36 | 10 | 8 |
| all 141 | 141 | 0.754 | 0.880 | | | | |

Nothing else moved: probes, catwalk and the plugin's own sentences are as they were to within 0.05.

What is still open:

- Labels did not generalise: a word is right as a label when its labels were trained on, and no better
  than before when they were not.  The 24 list words left out to find this out were then trained too
  (`widen.py --rest`, four more passes with `labels_rest*8`): their labels went from a gap of 0.43 (six of
  27 above 1) to 0.26 (one), and labels of shapes not trained on ("slow butler walk", "skating backward";
  `results/motion_labels_other_shapes.md`) from 0.35 to 0.24.  A new word needs its labels made by
  `labels()`.
- A dictionary word that was never trained on is as before: about one in eight has a gap above 1.  The
  shipped model has seen 98 % of the dictionary, in four plain frames each.
- Some trained-on misses remain, mostly non-words: "A person eliminatings forward." (teacher 3.88, student
  1.20), "A coleslaw walks forward." (0.44 against 4.23, new), "spider walk" (3.92 against 4.93), "scuttles
  sideways like a crab" (2.76 against 5.12: right direction, too much).
