# Repository hygiene proposal — NOT APPLIED

Read-only Git snapshot: initial_state.json. No Git state-changing command was run. Existing dirty source and bytecode were already dirty before this audit. .git logical file bytes: 29717451230; this does not equal transferable pack size.

| Tracked working-tree path | Bytes |
|---|---:|
| audit/naming/transductive_s1_scores.json | 22865244 |
| audit/naming/publication/reproduction/transductive_s1_scores.json | 22865244 |
| audit/naming/transductive_s2_scores.json | 22857311 |
| audit/naming/publication/reproduction/transductive_s2_scores.json | 22857311 |
| audit/naming/transductive_s0_scores.json | 22857268 |
| audit/naming/publication/reproduction/transductive_s0_scores.json | 22857267 |
| src/stego.pdf | 7906100 |
| audit/preflight/.cache/fontconfig/b0a71e6bf6a8a1a908413a823d76e21f-le64.cache-9 | 4877536 |
| audit/naming/.cache/fontconfig/b0a71e6bf6a8a1a908413a823d76e21f-le64.cache-9 | 4877536 |
| audit/dino2/.cache/fontconfig/b0a71e6bf6a8a1a908413a823d76e21f-le64.cache-9 | 4877536 |
| audit/dino/.cache/fontconfig/b0a71e6bf6a8a1a908413a823d76e21f-le64.cache-9 | 4877536 |
| audit/naming/publication/reproduction/inductive_s0_scores.json | 4632361 |
| audit/naming/inductive_s0_scores.json | 4632361 |
| audit/naming/inductive_s2_scores.json | 4632345 |
| audit/naming/publication/reproduction/inductive_s1_scores.json | 4632344 |
| audit/naming/publication/reproduction/inductive_s2_scores.json | 4632343 |
| audit/naming/inductive_s1_scores.json | 4632343 |
| audit/improve2/eleven_slices_contours.pdf | 4135346 |
| audit/improve2/eleven_slices_contours.png | 3714282 |
| results/figures/correspondence.gif | 3439368 |

Suggested ignore patterns, for future review only (adding an ignore does not untrack existing files):
```
**/__pycache__/
**/.cache/
**/torchinductor_*/
.venv*/
Dataset/
**/pytorch_data_dir/
**/weights/
**/*.ckpt
**/*.pth
**/*.pt
**/*.safetensors
logs/wandb/
```
Keep code, configs, provenance, small metadata and reports in Git. Store generated dense feature/prediction arrays in external artifact storage with SHA256 manifests. If binary artifacts truly belong in Git, consider LFS patterns for selected `.npy`, `.npz`, `.bin` and checkpoints only after reviewing existing history and quota; no blanket migration is proposed here. Duplicate reports and font caches account for large tracked working-tree files, but history-object attribution remains UNVERIFIED; no destructive cleanup recommended without a separate inventory.

Proposed tag command, NOT RUN:
```
git tag -a round5-phase-a-audit 6afbd3d0d0d14f12920c93780d85fbcd8d0d306a -m "Source revision audited in round5; dirty working-tree evidence recorded separately"
```
A Git tag names the commit, not the uncommitted audit/source state. Preserve initial_state.json and hashes alongside it.
