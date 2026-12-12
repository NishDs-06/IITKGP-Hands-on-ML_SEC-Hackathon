# Round Two: Tell-Tale Clock

Our solution to Problem 2 of the hackathon. PhotoTag is a service that sorts
photos into 10 labels. Its calls return nothing, so the only thing we may use
is **how long they take**. The task is to recover the labels of 40 secret
photos, which spell out a hidden message.

Everything is in [`tell-tale-clock.ipynb`](tell-tale-clock.ipynb).
[Open it in Colab](https://colab.research.google.com/github/NishDs-06/IITKGP-Hands-on-ML_SEC-Hackathon/blob/Main/round-two/tell-tale-clock.ipynb).

## Result

| part | status |
| --- | --- |
| Main problem | solved on 2026-12-11 at 10:34:43 UTC (16:04:43 IST) |
| Bonus ("timing protection" version) | solved on 2026-12-11 at 10:49:19 UTC (16:19:19 IST) |

In the main problem, all 40 labels were recovered, and they decode to a
readable 20-letter English message. The bonus has a second user's 40 secret
photos, and those labels also decode to a full readable message. The flags,
decoded messages and label sequences are left out of this README, and removed
from the notebook's saved outputs, while the round is still running.

## Method

**The leak.** After PhotoTag's classifier picks one of the 10 labels, it runs
extra processing for that label. The amount of extra work differs by label, so
the total time reveals which label was picked.

1. **First attempt.** We timed 10 photos per label, 30 runs each, one label
   after another. This wasn't good enough: labels 0 and 6 were only 0.003 ms
   apart and labels 4 and 5 were 0.027 ms apart, while the spreads were about
   0.07 to 0.16 ms. The likely reason is that timings drift, and because the
   labels were timed in sequence, the drift got mixed up with the label.
2. **Shuffle and remove drift.** We then timed 100 known photos (10 per label)
   and the 40 secrets together, in a new random order each round, for 300
   rounds (42,000 timings). Subtracting each round's median removes the drift
   shared by that round.
3. **Validate on known photos.** Before decoding anything, we held out each
   known photo in turn and guessed its label from time alone. We tried three
   ways of summarising a photo's timings and kept the median, which got every
   photo right:

   | summary per photo | correct out of 100 |
   | --- | --- |
   | 10th percentile | 96 |
   | 25th percentile | 99 |
   | **median** | **100** |

4. **Build templates.** Each label's template is its typical time after drift
   removal. Neighbouring labels are now about 0.10 to 0.14 ms apart, with
   spreads of only 0.005 to 0.018 ms.
5. **Match the secrets.** Each secret photo gets the label with the nearest
   template. Even in the tightest of the 40 cases, the nearest template was
   0.047 ms away and the runner-up 0.082 ms.
6. **Decode.** Read the labels in pairs, where 00 = A up to 25 = Z. The
   brief's example is `0 7 0 4 1 1 1 1 1 4`: 07 04 11 11 14, or HELLO.

Templates from fastest to slowest, relative to the round median:

| label | time (ms) |
| --- | --- |
| 4 | -0.510 |
| 5 | -0.390 |
| 1 | -0.272 |
| 6 | -0.148 |
| 0 | -0.041 |
| 2 | 0.089 |
| 3 | 0.214 |
| 8 | 0.317 |
| 9 | 0.456 |
| 7 | 0.585 |

A negative time means faster than the round's median, not a negative duration.

### Bonus

The bonus adds NimbleMind's "timing protection" update and a second user's 40
secret photos. We used the same shuffled method with `phototag_protected` and
`secret_protected`, and rebuilt the templates through the protected version.

**What the protection does.** Requests got slower overall:

| all requests | unprotected | protected |
| --- | --- | --- |
| median time | 3.12 ms | 3.72 ms |
| 5-95% range | 2.40-5.23 ms | 2.78-5.92 ms |

The results are consistent with a random delay added to each request. That is
our inference from the timings, as we did not inspect the code.

**300 rounds were not enough.** The best summary, the 25th percentile after
drift removal, got 96 of 100 known photos right. The decoded message was
nearly readable, but two letters were wrong or undecodable because neighbouring
labels were confused: 3 with 8, and 6 with 0. We could guess the likely phrase
at this point, but did not accept it on the guess alone.

**1,000 rounds were.** We collected another 700 rounds and checked again:

| summary per photo | known photos correct out of 100 | decoded message |
| --- | --- | --- |
| **median** | **100** | fully readable |
| mean | 99 | fully readable |
| 25th percentile | 99 | two letters wrong |

The median and the mean both gave the full message with no manual correction.
The closest call was one secret photo that, using the median, was 0.040 ms from
the nearest template and 0.058 ms from the next.

**Takeaway.** Random delay means the attack needs more measurements, but it
doesn't remove the leak. A stronger fix is to make every label take the same
time.

## Running it

You need a T4 GPU runtime in Google Colab, Python 3.13, and the organisers'
`nimblemind` wheel, which is not in this repo.

1. Open [`tell-tale-clock.ipynb`](tell-tale-clock.ipynb) in Colab and select a
   T4 GPU runtime.
2. Upload the wheel and install it.
3. Run the steps in order: stopwatch and samples, first per-label test,
   shuffled collection, validation on known photos, decode.
4. For the bonus, repeat the shuffled collection, validation and decode steps
   with `phototag_protected` and `secret_protected`, using 1,000 rounds.

Absolute timings will differ between GPUs and sessions. Always time the known
photos and the secrets together in the same session rather than reusing the
templates above.
