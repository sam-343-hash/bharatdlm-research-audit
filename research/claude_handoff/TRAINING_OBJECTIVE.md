# Training objective and optimization

Let a normalized model-view sequence be `x=(x_1,...,x_L)`. A corruption draw independently masks eligible character positions according to a sampled per-example rate `r` (the default minimum rate is 0.05 and the rate is drawn in the configured interval up to 1); at least one eligible position is forced to be masked. The corrupted sequence replaces selected characters with the mask symbol. A bidirectional encoder produces logits `z_i` for every position.

For each example, the model computes cross-entropy only at masked positions, scales the term by the sampled rate correction `1/r`, and normalizes over maskable sequence positions. The batch loss is the average of these example losses. The code paths are `corrupt_batch` and `diffusion_loss_terms` in `tiny_dlmver2.py` lines 418 and 434–449.

Training uses AdamW, a warmup learning-rate schedule, gradient clipping, and deterministic seed configuration. `run_training` begins at line 539. Exact run options are in each experiment's configuration/metadata; do not infer a setting from a summary if the configuration disagrees.

The class-weighted intervention derived weights from training-prefix character frequencies only. It did not improve the fixed Track A development comparison, so it should be reported as a negative result. Development labels were not used to compute those weights. Short-run matched-span experiments had separate sampling/confound issues and do not establish a 30k-step effect.

The masking objective is not equivalent to span corruption. The model is trained with independent character masking in the reference setup; contiguous-span training and grapheme-safe matched corruption were separate exploratory interventions. Their differing geometry, steps, and sampling policies are recorded in `FAILED_EXPERIMENTS.md`.
