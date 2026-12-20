"""Export BF16 inference weights and a manifest from the unquantized FP32 checkpoint."""

from core import *
import sys
import shutil
import hashlib
import tarfile

path = Path(sys.argv[1])
dest = ROOT / ("SmolLM2-135M-" + path.name)
model = init(path)
save(model, dest)
shutil.copy(path / "training.json", dest)
(dest / "README.md").write_text("""# PFD SmolLM2-135M experiment

Unquantized BF16 export after all-parameter denoising training on WikiText-2.
Base model HuggingFaceTB/SmolLM2-135M. Use the full/decode.py rolling
decoder from fwerkor/progressive-freezing-diffusion. Transformers generate()
does not apply the window mask. This early pilot can repeat or drift.
""")
with tarfile.open(str(dest) + ".tar.gz", "w:gz", compresslevel=1) as tf:
    tf.add(dest, arcname=dest.name)
with open(str(dest) + ".tar.gz", "rb") as f:
    print(hashlib.sha256(f.read()).hexdigest(), dest.name + ".tar.gz")
