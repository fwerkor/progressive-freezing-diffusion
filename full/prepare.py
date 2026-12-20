"""Prepare text deterministically, using the same raw snapshot as the byte pilot."""

from pathlib import Path
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
from core import corpus

Path("../runs").mkdir(exist_ok=True)
for split in ("train", "validation", "test"):
    f = hf_hub_download(
        "Salesforce/wikitext",
        f"wikitext-2-raw-v1/{split}-00000-of-00001.parquet",
        repo_type="dataset",
        revision="b08601e04326c79dfdd32d625aee71d232d685c3",
    )
    raw = "".join(pq.read_table(f)["text"].to_pylist()).encode()
    Path("../runs/" + split + ".txt").write_bytes(raw)
    Path("runs/" + split + ".ids").unlink(missing_ok=True)
    print(split, len(corpus(split)))
