import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Beta

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ActorCritic(nn.Module):
    def __init__(self, state_dim=20, hidden_size=128):
        super().__init__()
        self.hidden_size = hidden_size
        self.feature_layer = nn.Sequential(
            nn.Linear(state_dim, 128), nn.ReLU(),
            nn.Linear(128, hidden_size), nn.ReLU(),
        )
        self.gru = nn.GRU(hidden_size, hidden_size, batch_first=True)
        self.actor_beta_c = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(), nn.Linear(64, 2), nn.Softplus())
        self.actor_beta_m = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(), nn.Linear(64, 2), nn.Softplus())
        self.critic_value = nn.Sequential(nn.Linear(hidden_size, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x, h_in):
        features = self.feature_layer(x)
        gru_out, h_out = self.gru(features, h_in)
        beta_c_params = self.actor_beta_c(gru_out) + 1e-4
        beta_m_params = self.actor_beta_m(gru_out) + 1e-4
        values = self.critic_value(gru_out)
        return beta_c_params, beta_m_params, values, h_out


class PPOBuffer:
    def __init__(self):
        self.actions, self.states, self.logprobs, self.rewards = [], [], [], []
        self.values, self.is_terminals, self.hiddens = [], [], []
        self.elite_actions, self.elite_masks = [], []

    def clear(self):
        del self.actions[:], self.states[:], self.logprobs[:], self.rewards[:]
        del self.values[:], self.is_terminals[:], self.hiddens[:]
        del self.elite_actions[:], self.elite_masks[:]


class PPOAgent:
    def __init__(
        self,
        state_dim=20,
        lr=2e-4,
        gamma=0.99,
        lam=0.95,
        K_epochs=4,
        eps_clip=0.2,
        imitation_weight=0.0,    # [P1-7] 默认 0.0 回归纯 PPO 基线，需要时可开启做消融
    ):
        self.gamma = gamma
        self.lam = lam
        self.eps_clip = eps_clip
        self.K_epochs = K_epochs
        self.hidden_size = 128
        self.chunk_size = 64
        self.imitation_weight = imitation_weight  # [P1-7]
        self.policy = ActorCritic(state_dim, self.hidden_size).to(DEVICE)
        self.policy_old = ActorCritic(state_dim, self.hidden_size).to(DEVICE)
        self.policy_old.load_state_dict(self.policy.state_dict())
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr)
        self.MseLoss = nn.MSELoss()
        self.memory = PPOBuffer()

    def get_init_hidden_state(self, batch_size=1):
        return torch.zeros(1, batch_size, self.hidden_size).to(DEVICE)

    def choose_action(self, state, hidden_state):
        with torch.no_grad():
            state_tensor = state.clone().detach().unsqueeze(0).unsqueeze(0).to(DEVICE)
            beta_c_params, beta_m_params, value, new_hidden_state = self.policy_old(state_tensor, hidden_state)
            beta_c_params = beta_c_params[:, -1, :]
            beta_m_params = beta_m_params[:, -1, :]

            dist_bc = Beta(beta_c_params[:, 0], beta_c_params[:, 1])
            dist_bm = Beta(beta_m_params[:, 0], beta_m_params[:, 1])
            act_pc = dist_bc.sample().unsqueeze(1)
            act_pm = dist_bm.sample().unsqueeze(1)
            log_prob = dist_bc.log_prob(act_pc.squeeze(-1)) + dist_bm.log_prob(act_pm.squeeze(-1))
            action_vector = torch.cat([act_pc, act_pm], dim=-1)

        self.memory.states.append(state.cpu().numpy())
        self.memory.actions.append(action_vector.cpu().numpy().flatten())
        self.memory.logprobs.append(float(log_prob.cpu().item()))
        self.memory.values.append(float(value[:, -1, :].cpu().item()))
        self.memory.hiddens.append(hidden_state.cpu().numpy())
        return action_vector.cpu().numpy().flatten(), new_hidden_state

    # =========================================================================
    #  learn — 包含以下修复:
    #    [P1-7] imitation_loss 权重可配置（默认 0.0 = 纯 PPO）
    #    [P1-8] TBPTT: 跨 chunk 传递 detached hidden state
    # =========================================================================
    def learn(self):
        if len(self.memory.states) == 0:
            return

        rewards = self.memory.rewards
        values = self.memory.values + [0.0]
        is_terminals = self.memory.is_terminals
        advantages = []
        gae = 0.0
        for i in reversed(range(len(rewards))):
            mask = 1.0 - float(is_terminals[i])
            delta = rewards[i] + self.gamma * values[i + 1] * mask - values[i]
            gae = delta + self.gamma * self.lam * mask * gae
            advantages.insert(0, gae)

        returns = torch.tensor(advantages, dtype=torch.float32, device=DEVICE) + torch.tensor(self.memory.values, dtype=torch.float32, device=DEVICE)
        advantages = torch.tensor(advantages, dtype=torch.float32, device=DEVICE)
        if advantages.numel() > 1:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-7)
        else:
            advantages = advantages - advantages.mean()

        T = len(self.memory.states)
        old_states = torch.FloatTensor(np.array(self.memory.states)).to(DEVICE)
        old_actions = torch.FloatTensor(np.array(self.memory.actions)).to(DEVICE)
        old_logprobs = torch.FloatTensor(self.memory.logprobs).to(DEVICE)
        elite_actions = torch.FloatTensor(np.array(self.memory.elite_actions)).to(DEVICE)
        elite_masks = torch.FloatTensor(np.array(self.memory.elite_masks)).to(DEVICE)

        for _ in range(self.K_epochs):
            # [P1-8] TBPTT: 第一个 chunk 用存储的初始 hidden state，
            #         后续 chunk 用上一个 chunk 输出的 detached hidden state
            carry_hidden = None

            for start in range(0, T, self.chunk_size):
                end = min(start + self.chunk_size, T)
                chunk_states = old_states[start:end].unsqueeze(0)
                chunk_actions = old_actions[start:end].unsqueeze(0)
                chunk_logprobs = old_logprobs[start:end]
                chunk_returns = returns[start:end]
                chunk_advantages = advantages[start:end]
                chunk_elites = elite_actions[start:end].unsqueeze(0)
                chunk_masks = elite_masks[start:end].unsqueeze(0).unsqueeze(-1)

                # [P1-8] 首个 chunk 或 epoch 开头：用存储的 hidden state
                #         后续 chunk：用上一个 chunk 的输出（detach 截断梯度）
                if carry_hidden is None:
                    h_in = torch.FloatTensor(self.memory.hiddens[start]).to(DEVICE)
                else:
                    h_in = carry_hidden.detach()

                beta_c_params, beta_m_params, v_preds, h_out = self.policy(chunk_states, h_in)

                # [P1-8] 保存输出 hidden state 供下一个 chunk 使用
                carry_hidden = h_out

                dist_bc = Beta(beta_c_params[:, :, 0], beta_c_params[:, :, 1])
                dist_bm = Beta(beta_m_params[:, :, 0], beta_m_params[:, :, 1])

                act_pc = chunk_actions[:, :, 0]
                act_pm = chunk_actions[:, :, 1]
                logprobs = dist_bc.log_prob(act_pc) + dist_bm.log_prob(act_pm)
                dist_entropy = dist_bc.entropy() + dist_bm.entropy()

                logprobs = logprobs.view(-1)
                chunk_logprobs = chunk_logprobs.view(-1)
                chunk_advantages = chunk_advantages.view(-1)
                v_preds = v_preds.view(-1)
                chunk_returns = chunk_returns.view(-1)
                dist_entropy = dist_entropy.view(-1)

                ratios = torch.exp(logprobs - chunk_logprobs.detach())
                surr1 = ratios * chunk_advantages
                surr2 = torch.clamp(ratios, 1 - self.eps_clip, 1 + self.eps_clip) * chunk_advantages

                value_loss = self.MseLoss(v_preds, chunk_returns)
                policy_loss = -torch.min(surr1, surr2).mean()
                entropy_bonus = dist_entropy.mean()

                loss = policy_loss + 0.5 * value_loss - 0.01 * entropy_bonus

                # [P1-7] 仅当 imitation_weight > 0 时计算 imitation loss
                if self.imitation_weight > 0:
                    bc_mean = (beta_c_params[:, :, 0] / (beta_c_params[:, :, 0] + beta_c_params[:, :, 1])).unsqueeze(-1)
                    bm_mean = (beta_m_params[:, :, 0] / (beta_m_params[:, :, 0] + beta_m_params[:, :, 1])).unsqueeze(-1)
                    actor_mean_action = torch.cat([bc_mean, bm_mean], dim=-1)
                    unreduced_imitation_loss = nn.MSELoss(reduction='none')(actor_mean_action, chunk_elites.detach())
                    imitation_loss = (unreduced_imitation_loss * chunk_masks).mean()
                    loss = loss + self.imitation_weight * imitation_loss

                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
                self.optimizer.step()

        self.policy_old.load_state_dict(self.policy.state_dict())
        self.memory.clear()

    def save_brain(self, filename="ppo_model_v8_2.pth"):
        torch.save(self.policy.state_dict(), filename)

    def load_brain(self, filename):
        if os.path.exists(filename):
            state = torch.load(filename, map_location=DEVICE)
            self.policy.load_state_dict(state)
            self.policy_old.load_state_dict(state)
