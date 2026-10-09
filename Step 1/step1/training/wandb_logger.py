"""Weights & Biases logging for Step 1 (pattern of igen_ppo/igen_agents/utils/wandb_logger.py).

One run per (arm, seed); every series is logged against a custom `global_update` axis so
per-update, per-window and per-generation calls do not fight over wandb's step. Disabled or
missing wandb -> every method is a no-op, so training code needs no conditionals. A wandb
failure never crashes a run."""
from __future__ import annotations

import numpy as np


class WandbLogger:
    def __init__(self, project: str = "igen-emergent-step1", entity: str | None = None,
                 enabled: bool = True, mode: str = "online"):
        self.enabled = bool(enabled); self._wandb = None; self.run = None; self._fail = 0
        # the WANDB_MODE environment variable wins over the config (local checks run with WANDB_MODE=disabled);
        # before 2026-09-30 the config's mode was passed explicitly and silently overrode it (OBS 5.41)
        import os
        env_mode = os.environ.get("WANDB_MODE")
        if env_mode == "disabled":
            self.enabled = False
        # ONE W&B RUN PER BATCH, not per job (2026-10-09: Dawit's inbox was flooded — W&B emails per finished run, and a
        # batch makes 380-1,790 job runs). Job runs are now opt-in (IGEN_WANDB_PER_JOB=1); each batch still logs as one
        # run: scripts/upload_results.py uploads every result, figure and verdict at the end.
        if os.environ.get("IGEN_WANDB_PER_JOB", "0") != "1":
            self.enabled = False
        elif env_mode in ("online", "offline"):
            mode = env_mode
        if not self.enabled:
            return
        try:
            import wandb
            self._wandb = wandb; self._project, self._entity, self._mode = project, entity, mode
        except Exception as e:
            print(f"[wandb] disabled ({e})"); self.enabled = False

    def start(self, name: str, group: str, job_type: str, config: dict, tags=None):
        if not self.enabled:
            return
        try:
            self.run = self._wandb.init(project=self._project, entity=self._entity, name=name, group=group,
                                        job_type=job_type, config=config, mode=self._mode, tags=tags or [],
                                        reinit=True, settings=self._wandb.Settings(init_timeout=60))
            self._wandb.define_metric("global_update")
            self._wandb.define_metric("*", step_metric="global_update")
        except Exception as e:
            print(f"[wandb] init failed for {name} ({e}); logging disabled for this run"); self.run = None

    def _log(self, d: dict):
        if self.run is None:
            return
        try:
            self.run.log(d)
        except Exception as e:
            self._fail += 1
            if self._fail <= 3:
                print(f"[wandb] log failed ({e})")

    def log_update(self, global_update: int, gen: int, stats: dict, knobs):
        d = {"global_update": global_update, "gen": gen,
             "child/level": stats["level"], "child/deaths": stats["deaths"], "child/contacts": stats["contacts"],
             "child/novel_contacts": stats.get("novel_contacts", 0), "child/ate": stats["ate"],
             "child/mean_life_at_death": stats.get("mean_life_at_death", float("nan")),
             "ppo/entropy": stats["entropy"], "ppo/kl": stats["kl"], "ppo/clipfrac": stats["clipfrac"],
             "ppo/policy_loss": stats["policy_loss"], "ppo/value_loss": stats["value_loss"], "ppo/grad_norm": stats["grad_norm"],
             "body/loss": stats["body_loss"], "child/frac_masked": stats.get("frac_masked", 0.0),
             "knobs/ent_coef": knobs[0], "knobs/lr_scale": knobs[1], "knobs/gamma": knobs[2]}
        for i, (m, s, us) in enumerate(zip(stats["z_mean"], stats["z_std"], stats["u_std"])):
            d[f"z/mean_{i}"] = m; d[f"z/std_{i}"] = s; d[f"u/std_{i}"] = us
        for k in ("em_q", "em_omega", "em_loss", "em_n"):          # ADR-E46: emotion -> memory link
            if k in stats:
                d[f"em/{k[3:]}"] = stats[k]
        self._log(d)

    def log_window(self, global_update: int, gen: int, reward: float, level: float, knobs, sender: dict | None = None):
        d = {"global_update": global_update, "parent/window_reward": reward, "parent/window_level": level,
             "parent/ent_coef": knobs[0], "parent/lr_scale": knobs[1], "parent/gamma": knobs[2]}
        if sender:
            d["sender/grad_norm"] = sender.get("sender_grad_norm", float("nan"))
        self._log(d)

    def log_generation(self, global_update: int, gen: int, gen_best: float, final_eval: dict, parent_diag: dict):
        d = {"global_update": global_update, "gen/best_level": gen_best, "gen/eval_level": final_eval["level"],
             "gen/eval_mean_life": final_eval["mean_life"], "gen/eval_deaths": final_eval["deaths"]}
        for k, v in (parent_diag or {}).items():
            if isinstance(v, (int, float)):
                d[f"parent/{k}"] = v
            elif isinstance(v, list):
                for i, vv in enumerate(v):
                    d[f"parent/{k}_{i}"] = vv
        self._log(d)

    def log_final(self, global_update: int, deployed: dict, criteria: dict | None = None, probes: dict | None = None):
        d = {"global_update": global_update, "deployed/level": deployed["level"], "deployed/mean_life": deployed["mean_life"],
             "deployed/deaths": deployed["deaths"]}
        if criteria:
            d.update({"crit/C1_rho_u": criteria["C1"]["rho_u"], "crit/C1_rho_logits": criteria["C1"]["rho_logits"],
                      "crit/C2_gain": criteria["C2"]["gain_nats"], "crit/C3_partial_corr": criteria["C3"].get("abs_partial_corr", float("nan")),
                      "crit/C4_d_switch": criteria["C4"]["regime_switch"]["cohens_d"], "crit/C4_d_contact": criteria["C4"]["hazard_contact"]["cohens_d"],
                      "crit/C4_d_bmspike": criteria["C4"]["body_model_error_spike"]["cohens_d"]})
            d.update({f"crit/{c}_pass": int(criteria[c]["passed"]) for c in ("C1", "C2", "C3", "C4")})
        if probes and all(k in probes for k in ("C5", "B3", "B4")):     # lean probe sets (core/diag) skip this
            c5, b3, b4 = probes["C5"], probes["B3"], probes["B4"]
            d.update({"crit/C5_clamp_effect": c5["clamp_rel_effect"], "crit/C5_lesion_drop": c5["lesion_survival_drop"],
                      "crit/C5_pass": int(c5["passed"]), "probe/approach_hot": c5["base"]["approach"],
                      "probe/rest_injured": c5["base"]["rest_inj"], "probe/rest_healthy": c5["base"]["rest_ok"],
                      "probe/B4_novel_drop": b4["novel_drop_ratio"], "probe/B4_novel_first3": b4["novel_first3"], "probe/B4_novel_last3": b4["novel_last3"]})
            d.update({f"probe/B3_{k}_life_ratio": b3[k]["life_ratio"] for k in ("plane_perm", "action_perm", "mirror")})
        if self.run is not None:
            for k, v in d.items():
                if k != "global_update":
                    try:
                        self.run.summary[k] = v
                    except Exception:
                        pass
        self._log(d)

    def log(self, global_update: int, d: dict):
        """Any flat dict of numbers against the global_update axis (MU-1 life curves, MU-Bench streams)."""
        self._log({"global_update": global_update, **d})

    def summary(self, d: dict):
        if self.run is not None:
            for k, v in d.items():
                try:
                    self.run.summary[k] = v
                except Exception:
                    pass

    def finish(self):
        if self.run is not None:
            try:
                self.run.finish()
            except Exception:
                pass
            self.run = None
