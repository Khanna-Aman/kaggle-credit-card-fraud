# Security

This is a finished competition project, not a maintained service. If you find a security problem, such as a committed credential or unsafe handling of downloaded files, please report it privately through GitHub's **Report a vulnerability** button on the Security tab rather than in a public issue.

## How downloaded data is handled

The pipeline reads prediction files that other people published on Kaggle. They are treated as untrusted:

- each pack is downloaded into its own folder;
- files are read only as arrays and tables (`np.load(..., allow_pickle=False)`, `pandas.read_csv`, `pandas.read_parquet`); nothing in them is executed or unpickled;
- every column is checked before use (see `src/build_library.py`).

No credentials are stored in this repository. The Kaggle CLI reads its token from `~/.kaggle/kaggle.json` (or the `KAGGLE_USERNAME` / `KAGGLE_KEY` environment variables), outside the repo.
