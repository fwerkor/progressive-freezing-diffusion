import requests
import pathlib
import concurrent.futures
import hashlib

pathlib.Path("base").mkdir(exist_ok=True)
pathlib.Path("runs").mkdir(exist_ok=True)
m = "HuggingFaceTB/SmolLM2-135M"
metadata = requests.get(
    "https://huggingface.co/api/models/"
    + m
    + "/revision/93efa2f097d58c2a74874c7e644dbc9b0cee75a2?blobs=true",
    timeout=40,
).json()
revision = metadata["sha"]
assert revision == "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"
print(revision)
pathlib.Path("base/revision").write_text(revision)


def get(f):
    n = f["rfilename"]
    if n not in [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "generation_config.json",
        "model.safetensors",
    ]:
        return
    p = pathlib.Path("base") / n
    if p.exists() and p.stat().st_size == f.get("size"):
        return
    r = requests.get(f"https://huggingface.co/{m}/resolve/{revision}/{n}", stream=True, timeout=90)
    r.raise_for_status()
    sha = hashlib.sha256()
    with p.with_suffix(".part").open("wb") as out:
        for b in r.iter_content(1024**2):
            out.write(b)
            sha.update(b)
    if f.get("lfs"):
        assert sha.hexdigest() == f["lfs"]["sha256"]
    p.with_suffix(".part").replace(p)
    print(n, p.stat().st_size, sha.hexdigest())


with concurrent.futures.ThreadPoolExecutor(4) as pool:
    list(pool.map(get, metadata["siblings"]))
