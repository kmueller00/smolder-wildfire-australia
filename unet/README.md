# The U-Net: code and how it was run

The U-Net of the README is the same framework as the ConvLSTM with a different network in the middle and some additional
inputs. Its code is **not** in the `smolder` package of this repository, to keep the package as it was for the paper; the
differences are a patch of four files.

## What the patch contains

`unet_and_inputs.patch` (apply with `git apply unet/unet_and_inputs.patch` at the repository root):

| file | change |
|---|---|
| `smolder/models/backbones/unet.py` | new: `UNetStacked`, a shared 1 x 1 stem per time step, the steps stacked as channels (about 220), four levels of widths 64, 96, 128 and 192 and a bottom block, two 3 x 3 convolutions with group normalisation and a residual 1 x 1 skip per block, max pooling, bilinear upsampling with skip concatenation, a 1 x 1 head that predicts the issue day; 3.9 M parameters |
| `smolder/models/conv_lstm_lit_dual.py` | the option `backbone="unet"` (environment variable `BACKBONE=unet` in training), everything else (loss, validation, checkpoints) as for the ConvLSTM |
| `smolder/data/zarr_dual_datamodule.py` | the additional inputs: lightning climatology, population and distance to roads (`USE_HUMAN`), live fuel moisture (`USE_FMC`), a fire danger index built without look-ahead (`USE_FFDI`, `FFDI_PREFIX`), terrain statistics over land (`TERRAIN_LAND_STATS`) |
| `smolder/training/train.py` | reads `BACKBONE` |

The patch applies to the files of the commit that the paper's model was trained on (ea4e11d) and to this repository.

## Settings

`inputs_paperloss.env` holds the additional inputs and the loss of the paper (`SOFT_NEG=0.02`). The rest is the recipe of the
paper's model (50 epochs, cosine learning rate from 3e-4, patches of 384 px, batch 2 with 4 accumulation steps, the average of the
three best epochs on the validation patches of 2019). The U-Net was trained once (seed 123), 21.5 hours on one A100.

| file | purpose |
|---|---|
| `train_and_score.sbatch` | training (continued after a time limit by submitting it again), averaging of the three best epochs, national scoring of 2019 and the comparison with the paper's model; arguments in the header (`BACKBONE=unet`, `EXTRA_ENV=inputs_paperloss.env`) |
| `score_national.sbatch` | national scoring from the averaged model: `MODE=full` (2019), `MODE=y2020` (2020, once), memory settings that avoid running out of memory with the additional inputs (12 workers, 115 GB) |
| `analysis_national.sbatch` | every national analysis of `smolder.evaluation` on the stored scores (adaptive budget, operating points, fine bands, ROC and PR, diagnostics, comparison, event maps, inputs before fire), CPU |
| `importance.sh`, `explain_topk_unet.py` | permutation importance on 2020 with groups for the additional inputs (replaces `smolder/evaluation/explain_topk.py` for this model) |
| `compare_on_sample.py` | paired comparison with the paper's model on the 2019 sample |

The paths are those of the cluster of the project. The data of the additional inputs (population, roads, live fuel moisture, the fire
danger index, the lightning climatology) are not part of the Zenodo record; the Zenodo record has what the ConvLSTM and XGBoost need.

## Results

[docs/unet.md](../docs/unet.md); files in `results/experiments/unet/` and `results/experiments/final/unet_inputs_paperloss_seed123/`.
