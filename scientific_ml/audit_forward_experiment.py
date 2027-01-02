from pathlib import Path

from scientific_ml.audit_pinn import run_physics_audit

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"

if __name__ == "__main__":
    result = run_physics_audit(
        device="cpu",
        pinn_checkpoint=OUTPUT_DIR / "forward_experiment" / "temperature_pinn.pt",
        report_path=OUTPUT_DIR / "forward_experiment" / "physics_audit.json",
    )

    print("\nEXPERIMENT AUDIT RESULTS")
    print("========================")
    print(result)