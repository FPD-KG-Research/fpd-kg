"""Train the shared two-head FPD-KG student from any adapter's flat rows.

The shared trainer uses dataset-independent input rows and objectives.
"""
from .metaqa_train_smoke import main

if __name__ == "__main__":
    main()
