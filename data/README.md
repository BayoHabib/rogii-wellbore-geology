# Data policy

Raw and derived competition data are intentionally excluded from the public repository. To reproduce the experiments, place the licensed dataset under `data/raw/` and the prepared arrays under `data/npz/` using the paths expected by the experiment scripts.

Do not commit private well logs, credentials or generated training shards. A future public release may add a small synthetic fixture under `data/examples/`.
