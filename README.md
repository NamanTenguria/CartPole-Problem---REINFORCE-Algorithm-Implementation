# CartPole REINFORCE Trainer

Train a policy-gradient agent to balance the classic CartPole environment using PyTorch and the REINFORCE algorithm. The project provides a reusable training module, a command-line driver, and an example notebook for interactive exploration.

## Features
- Clean PyTorch implementation of the REINFORCE algorithm with configurable hyperparameters.
- Command-line interface for running experiments and saving metrics.
- Notebook walkthrough for exploratory runs and visualisations.
- Lightweight plotting helper to analyse training curves quickly.

## Project Structure
```
.
├── notebooks/
│   └── cartpole_reinforce.ipynb   # Example notebook using the module
├── scripts/
│   └── train.py                   # CLI for training runs
├── src/cartpole_reinforce/
│   ├── __init__.py
│   ├── agent.py                   # Policy network and REINFORCE agent
│   ├── training.py                # Training loop and configuration dataclass
│   └── visualization.py           # Plot helper for episode returns
├── docs/
│   └── cartpole_reinforce_report.pdf  # Original project write-up (optional reading)
├── requirements.txt
└── README.md
```

## Getting Started
1. Create and activate a virtual environment (recommended).
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage
- **Train from the command line**
  ```bash
  python scripts/train.py --episodes 750 --plot
  ```
  Additional options are available via `python scripts/train.py --help`.

- **Run the notebook**
  Open `notebooks/cartpole_reinforce.ipynb` in JupyterLab/Notebook after installing dependencies and run the cells top to bottom.

## Saving Results
Use the `--save-stats path/to/file.json` flag with the training script to persist episode returns, losses, and moving averages. Plots can be generated later by loading the JSON and calling `plot_training_curve`.

## Next Steps
- Experiment with alternative network sizes or learning rates in `AgentHyperparameters`.
- Extend `TrainingConfig` to support other Gym environments.
- Add evaluation or checkpointing utilities if you plan longer training runs.
