"""Single source of truth for every experiment parameter.

Change values here, then re-run generate_data.py -> evaluate.py -> plot.py.
"""

from pathlib import Path
import sys

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent
DATA_DIR = EXP_DIR / "data"
RESULTS_DIR = EXP_DIR / "results"
FIG_DIR = RESULTS_DIR / "figures"

# Make the repo-root modules (model.py, generate.py) importable from experiments/.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CKPT_PATH = ROOT / "checkpoints" / "ckpt.pt"
META_PATH = ROOT / "checkpoints" / "meta.pkl"

# Tiny Shakespeare, the dataset nanoGPT's shakespeare_char/prepare.py downloads.
INPUT_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
INPUT_SHA256 = "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
INPUT_PATH = DATA_DIR / "shakespeare" / "input.txt"
VAL_FRACTION = 0.1  # nanoGPT trains on the first 90%; prompts and human text come from the last 10%.

# Samples
N_PROMPTS = 200
PROMPT_CHARS = 40  # fixed length so prompts batch without padding
GEN_CHARS = 400  # generated once at full length; shorter lengths are prefixes

# Sampling (matches generate.py defaults)
TEMPERATURE = 0.8
TOP_K = 50

# Watermark
KEY = "nullmark-secret-01"
CONTEXT_LEN = 3
DELTAS = [0.5, 1.0, 2.0, 4.0]
GAMMAS = [0.25, 0.5]
MAIN_DELTA, MAIN_GAMMA = 2.0, 0.5  # repo defaults, used for the headline numbers

# Evaluation
ALPHA = 0.01
LENGTHS = [25, 50, 100, 200, 400]  # generated characters scored
EDIT_RATES = [0.0, 0.05, 0.1, 0.2, 0.3]
ROBUSTNESS_LENGTH = 200
QUALITY_LENGTH = 200
N_SWEEP_KEYS = 100  # fixed keys tried on the same null texts, to measure key-to-key variation


def wrong_key(sample_id: str) -> str:
    """A different wrong key per sample, so the null is not one lucky or unlucky key."""
    return f"wrong-key-{sample_id}"


def sweep_key(i: int) -> str:
    return f"sweep-key-{i:03d}"


def wm_condition(delta: float, gamma: float) -> str:
    return f"wm_d{delta:g}_g{gamma:g}"
