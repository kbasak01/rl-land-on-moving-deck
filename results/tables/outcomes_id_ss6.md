| Method | Episodes | crash | off_pad | hard_landing | bounce | timeout | p95 closing speed (m/s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ppo` | 1000 | 0 | 0 | 15 | 3 | 0 | 0.278 |
| `sac` | 1000 | 18 | 39 | 232 | 2 | 0 | 0.668 |
| `residual_ppo` | 1000 | 0 | 0 | 24 | 11 | 0 | 0.283 |
| `ppo_forecast` | 1000 | 0 | 0 | 18 | 2 | 0 | 0.281 |
| `residual_ppo_forecast` | 1000 | 0 | 0 | 25 | 4 | 0 | 0.278 |
| `ppo_sinusoid` | 1000 | 0 | 0 | 25 | 2 | 0 | 0.288 |
| `pid_track_descend` | 200 | 0 | 0 | 17 | 23 | 0 | 0.502 |
| `pid_feedforward` | 200 | 0 | 0 | 8 | 11 | 0 | 0.264 |
| `pid_feedforward_lowvz` | 200 | 0 | 0 | 9 | 21 | 0 | 0.181 |
| `pid_feedforward_lowvz_cut` | 200 | 0 | 0 | 9 | 15 | 0 | 0.181 |
| `gated` | 200 | 0 | 0 | 0 | 4 | 70 | 0.267 |
| `oracle_gated` | 200 | 0 | 0 | 0 | 0 | 71 | 0.254 |
| `gated_forecast` | 200 | 0 | 0 | 0 | 0 | 200 |  |
| `gated_forecast_tcn` | 200 | 0 | 0 | 0 | 0 | 167 | 0.204 |
