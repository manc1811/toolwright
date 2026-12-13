# Reward-hacking gallery

One file per case, written the moment the episode is found: reproducibility header, full transcript, symptom, root cause, fix (with the re-audit record), and the retrain delta or an honest "retrain pending".

Empty. Cases can only appear once training starts in Phase 4. Nothing here will be manufactured.

To capture a transcript:

```python
from toolwright_rl import render_episode

open("docs/gallery/NN-short-name.md", "w").write(render_episode(record))
```
