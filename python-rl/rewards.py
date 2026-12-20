class RewardCalculator:
    """
    Computes strictly zero-sum BattleTech rewards matching ARCHITECTURE.md §1.4:
      R^(1)_t = beta_vp * dVP
              + beta_bv * 2 * (dBV_surv1 - dBV_surv2) / (BV_init1 + BV_init2)
              + beta_kill * 2 * (dBV_alive1 - dBV_alive2) / (BV_init1 + BV_init2)
    """

    def __init__(self, beta_bv: float = 0.25, beta_kill: float = 0.0, beta_vp: float = 1.0):
        self.beta_bv = float(beta_bv)
        self.beta_kill = float(beta_kill)
        self.beta_vp = float(beta_vp)

        self.prev_bv1 = None
        self.prev_bv2 = None
        self.prev_alive_bv1 = None
        self.prev_alive_bv2 = None
        self.prev_vp1 = 0.0
        self.initial_bv1 = None
        self.initial_bv2 = None

    def reset(self):
        self.prev_bv1 = None
        self.prev_bv2 = None
        self.prev_alive_bv1 = None
        self.prev_alive_bv2 = None
        self.prev_vp1 = 0.0
        self.initial_bv1 = None
        self.initial_bv2 = None

    def compute_reward(self, payload):
        reward = 0.0
        reward_bv = 0.0
        reward_kill = 0.0
        reward_vp = 0.0

        if payload and "rewards" in payload:
            rew_dict = payload["rewards"]
            bv1 = float(rew_dict.get("bv1", 0.0))
            bv2 = float(rew_dict.get("bv2", 0.0))
            alive_bv1 = float(rew_dict.get("alive_bv1", bv1))
            alive_bv2 = float(rew_dict.get("alive_bv2", bv2))
            vp1 = float(rew_dict.get("vp1", 0.0))  # Already zero-sum from Java

            if self.prev_bv1 is None:
                self.prev_bv1, self.prev_bv2 = bv1, bv2
                self.prev_alive_bv1, self.prev_alive_bv2 = alive_bv1, alive_bv2
                self.prev_vp1 = vp1
                init1 = rew_dict.get("initial_bv1", 0.0)
                init2 = rew_dict.get("initial_bv2", 0.0)
                self.initial_bv1 = float(init1) if init1 and init1 > 0 else (bv1 if bv1 > 0 else 5000.0)
                self.initial_bv2 = float(init2) if init2 and init2 > 0 else (bv2 if bv2 > 0 else 5000.0)

            delta_bv1 = bv1 - self.prev_bv1
            delta_bv2 = bv2 - self.prev_bv2
            delta_alive1 = alive_bv1 - self.prev_alive_bv1
            delta_alive2 = alive_bv2 - self.prev_alive_bv2
            delta_vp1 = vp1 - self.prev_vp1

            total_initial_bv = max(self.initial_bv1 + self.initial_bv2, 1.0)
            reward_bv = self.beta_bv * 2.0 * (delta_bv1 - delta_bv2) / total_initial_bv
            reward_kill = self.beta_kill * 2.0 * (delta_alive1 - delta_alive2) / total_initial_bv
            reward_vp = self.beta_vp * delta_vp1

            if payload.get("game_over") and delta_vp1 == 0.0 and "win" in payload:
                win = payload.get("win", False)
                delta_vp1 = 1.0 if win else -1.0
                reward_vp = self.beta_vp * delta_vp1

            reward = reward_bv + reward_kill + reward_vp

            self.prev_bv1, self.prev_bv2 = bv1, bv2
            self.prev_alive_bv1, self.prev_alive_bv2 = alive_bv1, alive_bv2
            self.prev_vp1 = vp1
        elif payload and payload.get("game_over") and "win" in payload:
            win = payload.get("win", False)
            delta_vp1 = 1.0 if win else -1.0
            reward_vp = self.beta_vp * delta_vp1
            reward = reward_vp

        if payload is not None:
            payload["reward_components"] = {
                "bv": reward_bv,
                "kill": reward_kill,
                "vp": reward_vp,
            }

        return reward
