"""Run S4ECG's main.py, with a checkpoint after every epoch.

S4ECG writes last.ckpt only when the validation score improves, and it forgets the best
model when a run is resumed. This wrapper changes neither the model nor the training:
- it writes resume.ckpt after every epoch
- a resumed run still knows the best model so far

Run it from the S4ECG folder, with the same arguments as main.py.
"""
import os
import runpy
import sys
from pathlib import Path

import lightning.pytorch.callbacks as callbacks


class EveryEpochCheckpoint(callbacks.ModelCheckpoint):
    def on_validation_end(self, trainer, pl_module):
        super().on_validation_end(trainer, pl_module)
        if trainer.sanity_checking or trainer.state.fn != "fit":
            return
        path = Path(self.dirpath) / "resume.ckpt"
        part = path.with_suffix(".part")
        trainer.save_checkpoint(part)      # a job killed while writing keeps the previous file
        os.replace(part, path)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        # Lightning drops these when the output folder is a new one
        if Path(state_dict["best_model_path"]).is_file():
            for key in ("best_model_score", "best_model_path", "best_k_models", "kth_best_model_path", "kth_value"):
                setattr(self, key, state_dict[key])


if __name__ == "__main__":
    callbacks.ModelCheckpoint = EveryEpochCheckpoint    # before main.py imports it
    sys.path.insert(0, os.getcwd())
    sys.argv[0] = str(Path("main.py").resolve())
    runpy.run_path(sys.argv[0], run_name="__main__")
