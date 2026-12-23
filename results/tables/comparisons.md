| Quantity | a | b | Cell | Statistic | Estimate [95% CI] |
| --- | --- | --- | --- | --- | --- |
| p95 closing speed | `residual_ppo` | `pid_feedforward_lowvz` | id SS5 | 1 - p95(a) / p95(b) | -47.0 [-69.6, -36.8] |
| success | `residual_ppo` | `pid_feedforward_lowvz` | id SS5 | success(a) - success(b) | +4.1 [+1.2, +7.1] |
| success | `residual_ppo` | `pid_feedforward` | id SS6 | success(a) - success(b) | +6.0 [+2.0, +10.2] |
| p95 closing speed | `ppo_forecast` | `ppo` | id SS5 | 1 - p95(a) / p95(b) | -0.4 [-2.3, +2.3] |
| p95 closing speed | `ppo_forecast` | `ppo` | id SS6 | 1 - p95(a) / p95(b) | -0.4 [-6.3, +3.3] |
| p95 closing speed | `ppo_forecast` | `ppo` | unseen_vessel SS5 | 1 - p95(a) / p95(b) | -0.7 [-2.3, +1.4] |
| p95 closing speed | `ppo_forecast` | `ppo` | unseen_vessel SS6 | 1 - p95(a) / p95(b) | -0.4 [-3.3, +3.2] |
| p95 closing speed | `residual_ppo_forecast` | `residual_ppo` | id SS5 | 1 - p95(a) / p95(b) | -0.8 [-2.4, +0.9] |
| p95 closing speed | `residual_ppo_forecast` | `residual_ppo` | id SS6 | 1 - p95(a) / p95(b) | +1.9 [+0.4, +3.8] |
| p95 closing speed | `residual_ppo_forecast` | `residual_ppo` | unseen_vessel SS5 | 1 - p95(a) / p95(b) | -2.0 [-3.6, -0.3] |
| p95 closing speed | `residual_ppo_forecast` | `residual_ppo` | unseen_vessel SS6 | 1 - p95(a) / p95(b) | +0.0 [-1.9, +2.6] |
| success drop | `ppo` | `residual_ppo` | id SS5 -> unseen_seastate SS6 | drop(a) - drop(b) | -1.5 [-4.5, +1.7] |
| motion transfer | `ppo_sinusoid` | `ppo` | id SS5 | drop(a) - drop(b), drop = own training motion - other motion | +0.0 [+0.0, +0.0] |
