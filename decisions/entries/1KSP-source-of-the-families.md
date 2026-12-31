# 1KSP — The source of the LibreYOLO26 families

**Status:** accepted, 2026-12-31 (agent; the user did not decide it).

## Decision

1. The two families, LibreYOLO26 detect and LibreYOLO26 pose, come from the library `libreyolo` 1.10.0, commit
   `a25f88c84310e003c2478aee2ce642e952b5ed2c`. `UPSTREAM` in
   [`families/__init__.py`](../../libreyolo_exporter/families/__init__.py) holds the two values, and `export-env/` and
   `plugin/` pin the version.
2. Each family has the sizes `n`, `s`, `m`, `l` and `xl`. Each size has one checkpoint of the organization LibreYOLO on
   Hugging Face [@libreyolo-hugging-face]. `CHECKPOINTS` of each family holds the file name and the SHA-256.
3. The license of the weights is Apache-2.0 [@libreyolo-weights-license]. The datasets of the training have their own
   terms. `TRAINING_DATA` lists them.

## Reason

- 1.10.0 is the first release of LibreYOLO with LibreYOLO26.
- The SHA-256 shows that a file is the file of the page.

## Consequences

- The release is from 2026-12-28, so it is less than 14 days old. A rule for the age of a release refuses it until
  2027-01-11.
- LibreYOLO has the license MIT. The license of its code is not the license of its weights.

## Evidence

On 2026-12-31, the API of Hugging Face gave the license `apache-2.0` for each of the ten pages, and the SHA-256 of each
checkpoint was the value in `CHECKPOINTS`. The commit of each page was:

| Size | Detect | Pose |
|---|---|---|
| `n` | `f6ad57553687c5cbfcdc41a43f2ff45774816916` | `913c9d7e545e7b859de3f4bacc06fd738b93cf17` |
| `s` | `1457a12306f7685184d8f9a0270efd595de1f7b7` | `debed6bad1433d124d05a87cc92eff78945e17a0` |
| `m` | `0276ef451404304c75d20a5fbd571b5b4c9dbb16` | `7c264a6c719a161d006ed83076e0aaa57a87201e` |
| `l` | `89deff5fa33ba875b670cea9e55a2f58c6ecb721` | `3bd7e6e4b51d0c5a9cc23a379dd1060914f926e0` |
| `xl` | `c01b67411a3ed5cb61fd54871308c243599e5e2f` | `2f65b8cc340eadb10f7927e6d4c74587cc71f3bc` |
