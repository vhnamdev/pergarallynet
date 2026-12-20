"""Run train_kf.py or evaluate_realism.py with the policy class swapped for model_variants.VariantPolicy.

Usage: PERGA_VARIANT=d16 python -m perga64.ablate train <train_kf args>
       PERGA_VARIANT=d16 python -m perga64.ablate eval  <evaluate_realism args>
"""

import sys
from unittest.mock import patch

from . import evaluate_gate as gate, train_kf
from .model_variants import VariantPolicy

if __name__ == "__main__":
    mode = sys.argv.pop(1)
    with patch.object(train_kf, "BilateralPolicy", VariantPolicy), patch.object(gate, "BilateralPolicy", VariantPolicy):
        if mode == "train":
            train_kf.main()
        else:
            from . import evaluate_realism
            evaluate_realism.main()
