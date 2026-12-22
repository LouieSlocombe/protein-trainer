# CPU development environment

Run these commands from the repository root.

```bash
conda env create -f build_tools/environment.yml
conda activate protein-polar
python -m pip install --no-build-isolation --no-deps -e .
ruff check .
ruff format --check .
mypy
pytest
python -m build --no-isolation
```

Conda manages the environment. The editable install registers the local package
and its entry point. Record an exact platform-specific environment for each
campaign with `conda list --explicit > work/conda-spec.txt` after creating
`work/`. Check that private channel URLs contain no credentials before sharing.
Keep ORCA and the GPU software on the machines where they will run.
