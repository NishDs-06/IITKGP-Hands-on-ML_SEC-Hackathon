# Round One: Who's Behind the API?

Our solution to Problem 1 of the hackathon's first round. Five APIs each hide a
torchvision model, and the only thing we may use is **how long they take to
respond**. The task is to name the model behind each one, plus a sixth bonus
API that is "set up differently".

Everything is in [`iitkgpps1.ipynb`](iitkgpps1.ipynb).
[Open it in Colab](https://colab.research.google.com/github/NishDs-06/IITKGP-Hands-on-ML_SEC-Hackathon/blob/Main/Round-one/iitkgpps1.ipynb).

## Result

Both the main answer and the bonus were accepted by the package's checker.

| API | model |
| --- | --- |
| 0 | `resnet50` |
| 1 | `mobilenet_v2` |
| 2 | `vgg11` |
| 3 | `densenet121` |
| 4 | `resnet50` |
| Bonus | `resnet34`, running in 16-bit precision |

The candidates were `resnet18`, `resnet34`, `resnet50`, `vgg11`, `vgg16`,
`mobilenet_v2`, `densenet121` and `efficientnet_b0`.

## Method

1. **Measure.** Time each forward pass on random 224 x 224 inputs, with 20
   warm-up runs and `torch.cuda.synchronize()` around each call. Take the
   median in milliseconds.
2. **Use three batch sizes.** Timing at batch 1, 8 and 32 gives each model a
   three-number fingerprint. A single size is not enough: at batch 1,
   `resnet50` (7.42 ms) and `vgg11` (7.07 ms) look alike, but at batch 8 they
   are 33.75 and 47.98 ms.
3. **Build references.** Take the same fingerprint of all eight candidates on
   the same GPU. Weights are left random, since only the architecture matters
   for timing here.
4. **Match.** Score each API against each candidate by the mean absolute
   log-ratio of their timings. Lower is closer, and 0 is identical.
5. **Repeat.** Re-measure the references and APIs together for three rounds,
   because GPU timings drift. The best match was the same every time.

Scores from the last round:

| API | best match | score | runner-up | score |
| --- | --- | --- | --- | --- |
| 0 | `resnet50` | 0.016 | `vgg11` | 0.247 |
| 1 | `mobilenet_v2` | 0.015 | `resnet18` | 0.366 |
| 2 | `vgg11` | 0.013 | `resnet50` | 0.235 |
| 3 | `densenet121` | 0.020 | `resnet50` | 0.343 |
| 4 | `resnet50` | 0.006 | `vgg11` | 0.243 |

### Bonus API

No candidate matched the bonus API well in its normal setup, so we also varied
how each model was run: half precision, autocast, channels-last memory layout,
and input resized to 112, 160, 256 or 320 pixels.

`resnet34` in half precision came out on top (0.002), but the lead did not hold
when we repeated the top four at small batches. Small-batch timings were too
noisy to separate them, so we re-timed the 16-bit variants and the other close
matches at batch 16, 48 and 96:

| setup | score |
| --- | --- |
| `resnet34`, autocast | 0.025 |
| `resnet34`, half | 0.038 |
| `resnet50`, 112 px input | 0.111 |
| `mobilenet_v2`, channels-last | 0.121 |

Both leaders are `resnet34`, which settles the model. The timings do not
settle whether it uses autocast or full half precision, and the checker only
asks for the model name.

## Running it

You need a CUDA GPU, Python 3.13 on Linux x86_64, and the organisers' package
`nimblemind-1.0-cp313-cp313-linux_x86_64.whl`, which is not in this repo.

1. Open the notebook in Colab and select a GPU runtime (we used a T4).
2. Upload the wheel to `/content/`.
3. Run the cells in order.

Absolute timings will differ between GPUs and sessions. Always re-measure the
references in the same session rather than reusing the numbers above.
