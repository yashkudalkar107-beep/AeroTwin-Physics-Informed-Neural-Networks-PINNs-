from pathlib import Path

from scientific_ml.train_pinn import train_forward_pinn

OUTPUT_DIR = (
    Path(__file__).resolve().parent
    / "outputs"
    / "forward_experiment"
)

if __name__ == "__main__":
    results = train_forward_pinn(
        adam_epochs=2000,
        lbfgs_outer_steps=20,
        lbfgs_max_iter=50,
        n_interior=2048,
        n_initial=512,
        n_boundary=512,
        sampling_method="latin_hypercube",
        seed=42,
        output_dir=OUTPUT_DIR,
    )

    print("\nEXPERIMENT RESULTS")
    print("==================")
    print(results["metrics"])
    print("Checkpoint:", results["state_path"])