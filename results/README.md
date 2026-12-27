# Results

All files here were saved by the original experiments in `notebooks/original_experiments.ipynb`. The figures were redrawn from those saved outputs. The [limitations](../README.md#limitations) in the main README apply to every number.

| Path | Content |
|---|---|
| `inbreast/split_statistics.csv` | Size and class balance of the single INbreast split |
| `ablation/ablation_table.csv` | Metrics of the five variants, A1 to A5 |
| `ablation/metrics/` | One JSON file per variant, and `all_ablation_metrics.json` |
| `ablation/histories/` | Loss, AUC, Dice and IoU per epoch |
| `cross_validation/` | One JSON file per fold, and the summary tables |
| `cbis_ddsm/` | CBIS-DDSM metrics before and after fine-tuning, and the fine-tuning history |
| `figures/` | Figures used in the README and the paper |
| `archive/` | Superseded files. See its README before using anything in it |

Things to know when reading the files:

- **Two AUC values exist for the full model.** 0.9040 comes from evaluating the saved checkpoint and is the reported value. 0.8992 is the peak in the training log, and it is the value in `all_ablation_metrics.json`.
- **Two standard deviations exist for cross-validation.** `cv_vs_single_split_comparison.csv` has the sample value (AUC 0.0338), which is the reported one. `Final_5Fold_Summary.csv` has the population value (0.0302).
- **Two history files are incomplete.** A1 has 39 of 50 epochs and A3 has 23 of 31. `figures/ablation_training_curves.png` was drawn from the full notebook log.
- **One entry is repeated.** `cbis_finetune_history.json` has 15 entries for 14 epochs, because a resume repeated epoch 7.
