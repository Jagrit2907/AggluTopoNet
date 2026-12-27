"""14_experiment_tracking.py: Track experiments, hyperparameters, training performance, and results.
Includes both local structured JSON/CSV logging and an optional Weights & Biases (W&B) hook.
"""
import json
import csv
from pathlib import Path
from datetime import datetime

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

class ExperimentTracker:
    def __init__(self, project_name="AggluTopoNet", use_wandb=False, log_dir="outputs"):
        self.project_name = project_name
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True, parents=True)
        self.run_data = {
            "timestamp": datetime.now().isoformat(),
            "project": project_name,
            "parameters": {},
            "metrics": {}
        }
        
        if self.use_wandb:
            try:
                wandb.init(project=project_name, config={})
                print("[Tracker] Initialized Weights & Biases tracking.")
            except Exception as e:
                print(f"[Tracker] Notice: W&B login not detected ({e}). Using local logging.")
                self.use_wandb = False
        else:
            print("[Tracker] Initialized local experiment tracking.")

    def log_parameters(self, params_dict):
        """Log configuration hyperparameters."""
        self.run_data["parameters"].update(params_dict)
        if self.use_wandb:
            wandb.config.update(params_dict)

    def log_metrics(self, metrics_dict, step=None):
        """Log evaluation metrics."""
        self.run_data["metrics"].update(metrics_dict)
        if self.use_wandb:
            if step is not None:
                wandb.log(metrics_dict, step=step)
            else:
                wandb.log(metrics_dict)

    def compare_experiments(self, summary_table_path):
        """Save a comparison record across model configurations."""
        out_path = self.log_dir / "experiment_summary.json"
        with open(out_path, "w") as f:
            json.dump(self.run_data, f, indent=2)
        print(f"[Tracker] Experiment run successfully saved to {out_path}")
        if self.use_wandb:
            wandb.finish()

def log_metrics(metrics, filename="metrics_log.json"):
    with open(filename, "w") as f:
        json.dump(metrics, f, indent=2)

def log_parameters(params, filename="params_log.json"):
    with open(filename, "w") as f:
        json.dump(params, f, indent=2)

def compare_experiments(exp_list, output_csv="model_comparison.csv"):
    if not exp_list: return
    keys = list(exp_list[0].keys())
    with open(output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(exp_list)
