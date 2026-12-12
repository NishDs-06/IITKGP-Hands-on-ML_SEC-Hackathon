# Round Three: Fingerprints in the Noise

Our solution to Problem 3 of the hackathon. Six APIs each hide one of six
stolen CIFAR-10 models, and they return **only a label** (0 to 9). The task is
to work out which model is behind each API.

Everything is in
[`fingerprints-in-the-noise.ipynb`](fingerprints-in-the-noise.ipynb).
[Open it in Colab](https://colab.research.google.com/github/NishDs-06/IITKGP-Hands-on-ML_SEC-Hackathon/blob/Main/round-three/fingerprints-in-the-noise.ipynb).

## Result

| part | status |
| --- | --- |
| Main problem | solved on 2026-12-12 at 09:04:58 UTC (14:34:58 IST) |
| Bonus ("customised" API) | solved on 2026-12-12 at 09:06:16 UTC (14:36:16 IST) |

The checker accepted both answers. The flags, the per-API answers and the
bonus answer are left out of this README on purpose.

## The problem

We have the six candidate models, with full access to their weights:
`resnet18-alpha`, `resnet18-beta`, `vgg11-alpha`, `vgg11-beta`, `mobilenetv2`
and `densenet40`. Each alpha and beta pair has the same architecture and
differs only in training, so they take the same time to run and timing is no
help.

There are four defences:

- **Firewall.** Every image we send must stay within 8/255 of one of 500 given
  photos.
- **Quota.** 1000 images per API per session.
- **Shuffle.** The order of the APIs changes every time the package loads.
- **Clean-up.** Each API smooths the image, reduces its colour depth, adds
  noise or shifts it before classifying.

All six candidates classify all 500 photos correctly, so clean photos can't tell
the models apart.

## Method

**The idea.** A small, carefully chosen change to a photo can fool one model
while the others still get it right. If we build such images for each
candidate, an API that gets fooled by one set and not the others shows us
which candidate it is. The pattern of which sets fool an API is its
fingerprint.

1. **Copy the clean-ups.** We rebuilt the clean-ups as functions we can take
   gradients through: Gaussian blur (sigma 0.4 to 1.0), colour depth of 4 to 6
   bits (rounding with a straight-through gradient), Gaussian noise (std 0.005
   to 0.03) and shifts of up to 2 pixels.
2. **Craft the images.** For each candidate we made adversarial images with a
   change of at most 7.9/255 per pixel, just under the firewall limit so that
   rounding can't push an image over it. We used 40 PGD steps of 1.5/255, and
   averaged each step over 3 random clean-ups (EOT), so the images still work
   after an unknown clean-up. The loss (a margin loss with kappa 2) pushes the
   target candidate to a wrong answer and keeps the other five correct (weight
   1.0). Keeping the others correct is what separates the twins.
3. **Keep the most specific images.** We attacked all 500 photos for every
   candidate. Each image was tested under 20 random, harsher clean-ups and
   scored by how often it fooled its own candidate, minus the highest rate on
   any other candidate. We kept the 160 best per candidate. Their average
   scores:

   | candidate | mean specificity |
   | --- | --- |
   | resnet18-alpha | 1.00 |
   | resnet18-beta | 0.97 |
   | vgg11-alpha | 0.94 |
   | vgg11-beta | 0.95 |
   | mobilenetv2 | 1.00 |
   | densenet40 | 0.94 |

4. **Check offline first.** Before touching any API, we built a 6x6
   fingerprint table on the candidates under five fixed clean-ups (none, blur,
   4-bit, noise, shift). Each row is the set made for one candidate, each
   column the candidate being tested. The diagonal was 0.96 to 1.00 and every
   other cell was at most 0.06, under every clean-up.
5. **Probe each API once.** In a single session, we sent each API 6 sets x 160
   = 960 adversarial images, plus 40 clean photos as a baseline: exactly 1000.
   Each API was matched to the candidate whose table column was closest to the
   API's fooling pattern (taking the best of the five clean-ups). We
   cross-checked this against the set with the highest fooling rate, and both
   methods agreed for all six APIs. Each API's pattern was close to one-hot:
   about 1.0 on one set and at most 0.01 on the others.

Two things worth knowing:

- One candidate sits behind two APIs, which the brief allows.
- One API got 30% of the clean baseline photos wrong, so its clean-up is
  clearly strong. Its fingerprint was still clear.

**GPU memory.** On the T4, back-propagating through all 6 models x 3 EOT
draws at once ran out of memory. Taking the gradient one model at a time gives
the same result and fits in 15 GB.

### Bonus

The seventh, "customised" API started as one of the candidates and was changed
to weaken its fingerprint. We probed it the same way, with 1000 images. Its
fooling rate on its parent's set was about 0.5, roughly half the usual rate,
while every other set stayed at or below 0.01. Its clean error was 0.03. The
weaker pattern still pointed clearly to one candidate, and the checker
confirmed it.

**Takeaway.** We don't know exactly what NimbleMind changed in the customised
API. Its fingerprint was weaker, with about half the usual fooling rate on its
parent's set, but it was still clear enough to identify. This is one result
from one session, not a general rule.

## Running it

You need a T4 GPU runtime in Google Colab, Python 3.13, and the organisers'
version 2.0 `nimblemind` wheel, which is not in this repo. Version 1.0 has no
`nm.p3.remaining()`.

1. Open [`fingerprints-in-the-noise.ipynb`](fingerprints-in-the-noise.ipynb)
   in Colab and select a T4 GPU runtime.
2. Run the cells in order: install, setup and clean-ups, crafting, fingerprint
   table, probing, then check and bonus. Crafting takes roughly 10 to 25
   minutes on a T4.
3. Don't restart or reload the package between probing and `check()`, because
   the API order reshuffles. The crafted sets are saved to
   `/content/p3_sets.pt`, so a restart before probing doesn't need
   re-crafting.
