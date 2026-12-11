from pathlib import Path


root = Path(__file__).resolve().parent
__path__ = [str(root / "CRG-Net"), str(root)]
