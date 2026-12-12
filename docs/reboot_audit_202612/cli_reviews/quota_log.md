# LLM-Neo Dedicated CLI Review Quota Log (Decoupled from tri_review)

| Time (CST) | Agent | Effort / Tier | Status | Elapsed | In / Cache / Out Tokens | Notes |
|---|---|---|---|---|---|---|
| 2026-12-12 18:31:45 | opus-5.5 (`claude-opus-5-5`) | `high` (NO Fable) | ok | 115.9s | 14 / 203490 / 11023 | Stage-0 venue+narrative+matrix review |
| 2026-12-12 18:31:56 | astra (`gpt-6.3-astra`, sub=ON) | `xhigh` / `priority` (`ultrafast=OFF`) | ok | 363.8s | 1575205 / 1513600 / 10045 | Stage-0 lit+code+plan review |

| 2026-12-12 19:13:01 | astra-L (`gpt-6.3-astra`) | `ultra` (NO Fable) | ok | 510.8s | 5265712 / 5160576 / 14422 | Stage-3 L-level audit -> `02_astra_L_review.md` |
| 2026-12-12 19:13:01 | opus55-L-code (`claude-opus-5-5`) | `high` (NO Fable) | ok | 236.6s | 12 / 253891 / 24208 | Stage-3 L-level audit -> `02_opus55_L_code_audit.md` |
| 2026-12-12 19:13:01 | opus55-L-plan (`claude-opus-5-5`) | `high` (NO Fable) | ok | 236.7s | 20 / 511565 / 18392 | Stage-3 L-level audit -> `02_opus55_L_plan_and_journal_audit.md` |
