# IIT KGP Hackathon

Our work for the IIT KGP hackathon: the two online-round submissions that got us
selected, and our solutions from the hackathon itself. Each directory has its
own README.

| stage | directory | problem | status |
| --- | --- | --- | --- |
| Hackathon, round one | [`Round-one/`](Round-one/) | **Identifying hidden models from API timing** | main + bonus solved |
| Hackathon, round two | [`round-two/`](round-two/) | **Tell-Tale Clock: class-label leakage through timing** | main + bonus solved |
| Hackathon, round three | [`round-three/`](round-three/) | **Fingerprints in the Noise: identifying models with adversarial examples** | main + bonus solved |
| Online round | [`PS-1/`](PS-1/) | **Backdoor detection from hardware performance counters** | complete |
| Online round | [`PS-2/`](PS-2/) | **Black-box adversarial attack on a CNN** | complete |

## Hackathon: round one

**Who's Behind the API?** Five APIs each hide one of eight torchvision models,
and only their response time may be used. We time each API at three batch
sizes, do the same for every candidate on the same GPU, and pick the closest
match.

| API | 0 | 1 | 2 | 3 | 4 | Bonus |
| --- | --- | --- | --- | --- | --- | --- |
| **Model** | `resnet50` | `mobilenet_v2` | `vgg11` | `densenet121` | `resnet50` | `resnet34` (16-bit) |

The checker accepted both the main and the bonus answer. See
[`Round-one/README.md`](Round-one/README.md) for the method and
[`Round-one/iitkgpps1.ipynb`](Round-one/iitkgpps1.ipynb) for the notebook.

## Hackathon: round two

**Tell-Tale Clock.** PhotoTag sorts photos into 10 labels, then does extra
work that depends on the label, so its response time gives the label away. We
built a timing template for each label from example photos with known labels,
then used the templates to recover the labels of 40 secret photos. The labels
decode to a 20-letter message, which is the flag.

| | |
| --- | --- |
| Known photos labelled correctly from time alone | **100 of 100**, checked before decoding the secrets |
| Secret labels recovered | 40 of 40 |
| Measured on | Tesla T4, Google Colab |
| Bonus | solved, 40 of 40 labels recovered |

For the bonus, NimbleMind's "timing protection" update made requests slower,
but the label still leaked: 1,000 rounds of timing recovered a second user's
40 labels.

The flags are left out while the round is still running. See
[`round-two/README.md`](round-two/README.md) for the method and
[`round-two/tell-tale-clock.ipynb`](round-two/tell-tale-clock.ipynb) for the
notebook.

## Hackathon: round three

**Fingerprints in the Noise.** Six APIs return only a label, and each hides
one of six stolen CIFAR-10 candidates. Two pairs are twins with the same
architecture but different training, so timing can't separate them. For each
candidate, we crafted adversarial images that fool that candidate and keep the
other five correct, made robust to the unknown clean-up step: blur,
colour-depth reduction, noise and small shifts. We checked the 6x6 fingerprint
table offline on the candidates first. Then each API was probed once within
its 1000-image quota, in a single session, and each was matched to the
candidate whose images fooled it.

| | |
| --- | --- |
| Candidates | 6 (two twin pairs) |
| Firewall | within 8/255 of the 500 given photos (we used 7.9/255) |
| Quota used | 1000 of 1000 per API |
| Fingerprint table | diagonal 0.96 to 1.00, off-diagonal at most 0.06, under five clean-ups |
| Bonus | solved |

The checker accepted both the main answer and the bonus.

The flags and answers are left out of the READMEs on purpose. See
[`round-three/README.md`](round-three/README.md) for the method and
[`round-three/fingerprints-in-the-noise.ipynb`](round-three/fingerprints-in-the-noise.ipynb)
for the notebook.

## Online round

### PS-1 — Backdoor detection from hardware performance counters

A one-class detector for backdoor-triggered inferences. The training data is
800 HPC traces (cache-references, cycles, LLC-loads) from clean inferences
only, so the detector learns what clean traces look like and flags the ones
that don't fit. It is a three-component Gaussian mixture on the standardised
counters, scored by negative log-density, with the threshold set on held-out
clean traces.

| | |
| --- | --- |
| **Model** | Gaussian mixture, 3 components, full covariance |
| **Threshold** | 4.664, calibrated to a **10 %** clean false-positive rate |
| Clean FPR on held-out traces | 0.049 at a 0.05 target (20 random splits) |
| **AUROC, real backdoor traces** | **0.865** (z-score, Mahalanobis, PCA, one-class SVM: 0.46 to 0.52) |
| AUROC, synthetic counter shifts | 0.858 mean, 0.767 for the hardest direction |
| Training traces removed | none |

The training set has no backdoor traces, so the hidden test score can't be
measured locally. The real-backdoor AUROC comes from the public traces of
Alam et al. (DATE 2024), which use different counters and hardware, and is
there to compare methods. See [`PS-1/README.md`](PS-1/README.md) for usage and
[`PS-1/reports/report.pdf`](PS-1/reports/report.pdf) for the written report.

![PS-1 clean traces and decision boundary](PS-1/reports/figures/fig_data.png)

### PS-2 — Black-box adversarial attack on a CNN

A decision-based (**hard-label**) attack on the provided CIFAR-10 CNN: the
model may be queried at arbitrary inputs and only its predicted label read —
no architecture, parameters, logits or intermediate outputs. One adversarial
`.png` is produced for each of the 1000 clean images.

| | |
| --- | --- |
| **Attack success rate** | **100.00 %** (1000/1000) |
| **PSNR** | mean **49.00 dB** |
| **SSIM** | mean **0.99762** |
| L2 per image (0-255 scale) | mean 59.0, median 58.3 |
| L-inf per image (0-255 scale) | mean 6.9, median 7 |
| Model inferences | **16,900 per image** |

Measured by reading the submitted `.png` files back from disk and querying the
provided model. See [`PS-2/README.md`](PS-2/README.md) for the method and
[`PS-2/report/report.pdf`](PS-2/report/report.pdf) for the written report.

![PS-2 examples](PS-2/report/examples.png)
