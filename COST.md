# Cost and time

Only measured numbers belong here. Fill in the Colab rows from `timing.py` and from each
`runs/<arm>/train_summary.json` (`meta.minutes`).

| Where | Measurement | Value | Source |
|---|---|---|---|
| Cloud container, 4 CPUs, no GPU | train step, batch 2, fake ~640×480 images | 0.112–0.124 s | `train.py --smoke` timing lines |
| Same | train step, batch 4 | 0.181 s | fake 80-photo run |
| Same | identity test, 20 photos, 2 inits | completed; peak memory not recorded | `adapter/identity_check.py` |
| Colab GPU | s/step, s/image | _fill in_ | `timing.py` |
| Colab GPU | minutes per arm (sweep + final) | _fill in_ | `train_summary.json` |

Dollar cost: Colab's free tier costs $0. If compute units are used, record the units shown in
Colab's resource panel. Do not estimate.
