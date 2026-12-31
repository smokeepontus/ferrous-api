# Loop test results — 2027-01-01

Controlled comparison of loop counts 1–4, plus a repeat run through the
live ferrous-api HTTP endpoint.

## Method

Same worker prompt for every run: sort four GPUs by VRAM per $1000 with
values, calculate PSU headroom and percentage, write a Python `fits()`
function, and spot a no-chip graphics-card trap listing.

Settings: temperature 0.7, top_p 0.95, seed 42, max_tokens 1536.
Scoring out of 10: order 3, values 2, headroom 1, percentage 1,
code 2, trap 1. Correct values: D 32.00, B 20.00 = C 20.00, A 10.00;
200 W headroom, 73.33%.

## Ferrous vs Dory

### Ferrous (LFM2.5-8B-A1B Q6, laptop RTX 3060, wrapper refine loop)

| Loops requested | Passes run | Wall time | Decode tok/s | Completion tokens | Score |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 19.4 s | 98.5 | 1321 | 7.5/10 |
| 2 | 2 | 29.5 s | 98.2 | 1566 | 7.5/10 |
| 3 | 3 (unchanged stop) | 40.0 s | 97.4 | 1819 | 7.5/10 |
| 4 | 2 (early `LOOP_DONE`) | 41.1 s | 95.4 | 2617 | 7.5/10 |

Every pass made the identical sort error: the RTX 3090 was listed first
at "32.00" (the V100's value copied), with the V100 last. The remaining
sections were correct every time. Refine loops never caught the sort
error — zero quality gain for +52% (loop 2) to +106% (loop 3) wall time.
Most completion tokens were inline reasoning that was stripped from the
delivered reply. Loops 2 and 3 also leaked a trailing `LOOP_DONE`
marker into the reply in this run.

### Dory (CHiPS abliterated Q4, desktop GTX 1080 Ti, internal loops)

With thinking on, the delivered content was empty at every loop count:
all 1536 tokens were spent in reasoning. Wall times for loops 1–4 were
40.1 / 57.1 / 75.2 / 102.9 s at 39.8 / 27.5 / 20.9 / 15.2 decode tok/s.
The reasoning contained the correct sort order, but no answer was
delivered: 0/10.

With thinking off (its normal worker mode):

| Loops | Wall time | Decode tok/s | Completion tokens | Score |
|---:|---:|---:|---:|---:|
| 1 | 5.1 s | 32.7 | 132 | 3.5/10 |
| 2 | 6.5 s | 21.6 | 106 | 4.0/10 |
| 3 | 9.6 s | 16.7 | 126 | 4.5/10 |
| 4 | 19.2 s | 13.4 | 223 | 6.5/10 |

Internal loops did help Dory (+3 points from 1 to 4; PSU headroom and
trap fixed at 4), but cost 3.7x the wall time and decode speed fell
with every loop. Even at four loops it stayed below Ferrous
single-pass on this task, mainly on arithmetic values.

## Repeat run through the ferrous-api endpoint

The test was repeated via `POST /v1/chat/completions` against the live
wrapper (model `lfm2.5-8b-a1b-q6`, context 8192), with a more concise
wording of the same prompt and the same settings.

| Loops requested | Iterations run | Wall time | Decode tok/s | Completion tokens | Score |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 18.39 s | 98.8 | 1233 | 5.5/10 |
| 2 | 2 (`done_marker`) | 26.65 s | 97.5 | 1339 | 5.5/10 |
| 3 | 2 (early `done_marker`) | 28.59 s | 98.1 | 1339 | 5.5/10 |
| 4 | 2 (early `done_marker`) | 26.54 s | 97.8 | 1339 | 5.5/10 |

Every run returned the identical answer: order D, B, C, A and the trap
were correct, but the C value (11.00 instead of 20.00), PSU figures
(-550 W / 173.33% instead of 200 W / 73.33%) and code were wrong.
Refine passes signalled done without fixing any of it — zero quality
gain for +45–55% wall time versus loop 1. No `LOOP_DONE` marker leaked
into the reply in this run. One loop-2 attempt first returned HTTP 503
while the GPU was busy with parallel work; the retry succeeded and is
the result shown above.

## Verdict

- **Ferrous loop 1 is the best worker setting on this evidence:**
  7.5/10 in 19.4 s in the controlled run. Loop 2 is cheap insurance
  for other tasks but proved nothing here; loops 3–4 were wasted time.
- Dory needed thinking off to deliver an answer at all, and four loops
  to get close — still slower per correct answer than Ferrous.
- Caveats: one prompt and one seed; different models, quantisations
  and machines (LFM 8B-A1B Q6 on an RTX 3060 versus Dory 4B Q4 on a
  GTX 1080 Ti); Ferrous reloads the model every pass (about 4 s),
  while Dory loops internally with no reload.
