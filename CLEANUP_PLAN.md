# Repo cleanup and artifact offload — measured plan

Measured 2026-10-05 on `/home/work/model/synapse` (branch `things-eeg2-port`).
Nothing below has been executed. Sizes are `du` on the live tree.

## What is actually here

| path | size | what it is |
|---|---|---|
| `src/ckpt_dir/` | **274 G** | 20 runs, 56 Stage-2 `checkpoint-*` dirs, 40 Stage-1 `.pth` |
| `src/output/` | 34 G | generated images from past evals |
| `.git/` | **26 G** | of which 24 G is unreachable garbage, see below |
| `src/log/` | 11 G | 50 tensorboard `events.out.tfevents*` |
| `src/pretrain_models/` | 6.4 G | 14 encoders (106 M each) + CLIP embed caches (4.7 G) |
| `src/logs/` | 101 M | plain-text chain logs |
| `src/diffusers/` | 33 M | vendored upstream copy, **not the one Python imports** |
| everything else | ~2 M | the actual code, configs, scripts, docs |

**Total 350 G. The part that is irreplaceable and not regenerable is under 10 G.**

## 1. `.git` is 26 G and 24 G of it is garbage — free, reversible-free win

Four packs:

| pack | size | objects | reachable from any ref |
|---|---|---|---|
| `3b6b5edf` | 13 G | 5 | **0** |
| `30aa0ec3` | 11 G | 4 | **0** |
| `5232daa0` | 12 M | 1824 | 1824 |
| `de6cdbc6` | 64 K | 46 | 46 |

Plus 5,606 loose objects, 2.66 G. The largest blob reachable from any branch or tag is
`src/TopKRetrival.ipynb` at 1.9 M. So the nine giant objects are an aborted `git add` of
checkpoints that was backed out of the index and never pruned. **The real history is 12 M.**

```
git reflog expire --expire-unreachable=now --all
git gc --prune=now
```

Irreversible for those nine objects, which is the point. Reflog holds 8 entries; check them
first if any aborted commit is worth recovering.

## 2. The repo does not currently contain what it takes to run it

`.gitignore` excludes `tools`, `*.sh`, `*.json`. The effect:

| | on disk | tracked |
|---|---|---|
| `src/config/*.json` | 55 | 16 |
| `src/*.sh` | 34 | 9 |
| `src/tools/*` | 40 | **0** |

A clone gets `train_ae.py` and `train_ldm.py` but not the configs that drive them, not
`run_paper_eval.sh`, and none of the verification tooling. That is the single thing standing
between this repo and "clone it and run it".

## 3. `src/diffusers/` is dead weight

1,600 of the 1,628 tracked files are a vendored copy of the diffusers repo. It has no
`__init__.py` at its root, and `python3 -c "import diffusers"` run from `src/` resolves to
`site-packages/diffusers 0.32.2` — which is what `requirements.txt` pins. Deleting the
vendored tree changes nothing at runtime and makes the repo legible as a project rather than
a diffusers fork.

`requirements.txt` is a 300-line `pip freeze` of the whole machine: RAPIDS, dask, cuDF,
jupyter. The real dependency set is about twenty lines.

## 4. None of the 274 G of checkpoints backs the ICASSP paper

`ckpt_dir/` holds only `tviz_*`, `things2_*` and `*_nice*` runs — the follow-up work on this
branch. There is no `EEG_LDM` run, which is the CVPR40 configuration that produced FID 46.91.
That matches `paper/RESULTS_VERIFIED.md` §9: the published result does not reproduce here
because the local CVPR40 data is the wrong data, and the reproducible original was packaged
separately.

So this is not "preserve the paper's artifacts". It is "decide how much follow-up experiment
history to keep", which is a much cheaper question.

### Inside the 274 G

| | size | note |
|---|---|---|
| `checkpoint-0` × 12 | **47 G** | step 0, i.e. an untouched copy of SD 2.1's UNet, one per run |
| `*/unet` | 144 G | 3.4 G each |
| `*/ema_unet` | 37 G | 3.4 G each; dead for any run evaluated with EMA off |
| `*/ip_adaption` | **693 M** | the adaptation module — the only novel weights in Stage 2 |
| `EEG_condition_*` | ~39 G | Stage-1 `.pth`, 40 files |

`checkpoint-0` is reproduced by `from_pretrained("stabilityai/stable-diffusion-2-1")`.
Deleting all twelve frees 47 G and loses nothing.

## Proposed tiers

**A — stays in git, ~2 M.** Code, all 55 configs, all 34 chain scripts, `tools/`, README,
REPRODUCE.md, `paper/icassp/`. Needs the `.gitignore` fix.

**B — goes to Drive, ~9 G.** This is the set that is both irreplaceable and small enough to
live in an ordinary Drive:
- every `ip_adaption/` — 693 M
- `pretrain_models/*.pth` — 1.5 G, the Stage-1 encoders
- `src/log/` tensorboard — 11 G raw, ~7 G gzipped (measured 66% on a 480 M file)
- `src/logs/` text — 101 M

**C — decide per run, 265 G.** `unet` and `ema_unet`. Keeping only the checkpoint that was
actually evaluated for each run, and dropping `ema_unet` where EMA was off, takes this to
roughly 40 G. `ICASSP_RESULTS.md` records which step was evaluated for each run.

**D — delete, 81 G.** `checkpoint-0` (47 G) and `src/output/` (34 G). Both regenerate: the
first from the SD 2.1 release, the second by running `run_paper_eval.sh` against a kept
checkpoint.

Doing A+B+D and the git gc takes the tree from **350 G to about 60 G** without uploading
anything large and without losing anything that cannot be rebuilt.
