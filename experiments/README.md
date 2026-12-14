# Experiments

Keep small human-readable YAML configurations in `configs/`; put generated results in `results/` (ignored by Git). Record important summarized outcomes in the paper or a reviewed markdown table, not massive logs.

Record run ID, Git commit, dataset/version/split, architecture, seed, optimizer and learning rate, batch size, epochs, metric definitions, compiler/flags, CPU, elapsed time, and failures. Compare like-for-like conditions and repeat seeds where feasible. `configs/example.yaml` is a proposed configuration, not currently parsed by the application or a completed experiment.
