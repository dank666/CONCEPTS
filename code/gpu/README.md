# Model answers and representations on a GPU

The raw data behind Online Appendix P (yes/no answers of six models to every object and attribute in four phrasings,
and their representations of the objects) were generated on one rented 48 GB GPU.

Locally, after `leuven.py` and `extra_objects.py`:

    python code/gpu/build_pack.py

writes `items.json` (objects, attributes and prompts) and `manifest.json` (pinned model revisions and per-file hashes;
the one used for the paper is included) and packs them with `run_gpu.py` into `data/gpu/truelattice_gpu.tar.gz`.
On the server:

    pip install -r requirements.txt
    python run_gpu.py check
    python run_gpu.py download --models all
    python run_gpu.py trial --model mistral-7b
    python run_gpu.py run --models all --extras_prompts v1,v2,v3,v4
    python run_gpu.py pack

`download` checks every file against the manifest; `trial` estimates the run time; `pack` writes one archive per
domain. Unpack them into `data/gpu/results/<domain>/` and run `code/model_lattice.py <domain>`.
