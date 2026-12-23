from pathlib import Path

import pytest, torch, json

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def root() -> Path:
    return ROOT


@pytest.fixture(scope="session")
def cadrage_dir(root: Path) -> Path:
    return root / "docs" / "cadrage"

@pytest.fixture(scope="module", autouse=True)
def create_test_memory_bank():

    model_dir = Path("models/patchcore_bottle")
    model_dir.mkdir(parents=True, exist_ok=True)

    # Créer une Memory Bank artificielle
    memory_bank = torch.randn(50, 1536)

    torch.save(
        memory_bank,
        model_dir / "memory_bank.pt"
    )

    # Adapter la configuration
    config_path = model_dir / "config.json"

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    config["memory_bank"]["file"] = "memory_bank.pt"
    config["memory_bank"]["shape"] = [50, 1536]
    config["memory_bank"]["sha256"] = None

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=4)

    yield