import os
from datetime import datetime
from pathlib import Path

import cv2
import hydra
import numpy as np
import torch
from dotenv import load_dotenv
from omegaconf import DictConfig
from torch import nn
from torch.distributions import Normal
from torch.distributions.kl import kl_divergence
from torch.nn import functional as F
from tqdm import tqdm

from cloud_storage import upload_config
from env_wrapper import make_env
from experience_replay import ExperienceReplay
from metrics import Metrics
from models.rssm import RSSMOutput
from utils import (
    collect_observations,
    initialize_models,
    load_checkpoint,
    model_wrapper,
    plot_metrics,
    record_losses,
    save_checkpoint,
    save_experience_replay,
    write_video,
)

load_dotenv(Path(__file__).parent / ".env")


def execute_one_run_with_planner(
    cfg: DictConfig, device: str, env, rssm, encoder, planner, action, observation, belief, state, explore
):
    with torch.no_grad():
        encoded = encoder(observation.to(device))
        rssm_out = rssm(state, action.unsqueeze(0), belief, encoded.unsqueeze(0))
        belief = rssm_out.det_hidden_states[-1]
        state = rssm_out.posterior_states[-1]
        action = planner(belief, state)
        if explore:
            action = action + cfg.action_noise * torch.randn_like(action)
        action = action.clamp(planner.min_action, planner.max_action)
        next_obs, reward, done = env.step(action[0].cpu())
    return belief, state, action, next_obs, reward, done


def collect_with_planner(
    cfg: DictConfig, device: str, env, rssm, encoder, planner, experience_replay: ExperienceReplay, metrics: Metrics
):
    belief = torch.zeros(1, cfg.belief_size, device=device)
    state = torch.zeros(1, cfg.state_size, device=device)
    action = torch.zeros(1, env.action_size, device=device)
    observation = env.reset()
    episode_reward = 0.0
    for _ in tqdm(range(cfg.max_episode_length // cfg.action_repeat)):
        belief, state, action, next_obs, reward, done = execute_one_run_with_planner(
            cfg, device, env, rssm, encoder, planner, action, observation, belief, state, explore=True
        )
        experience_replay.append(observation, reward, action.squeeze(0).cpu(), done)
        episode_reward += reward
        observation = next_obs
        if done:
            break
    metrics.steps.append(env.t + metrics.last_step)
    metrics.episodes.append(metrics.last_episode + 1)
    metrics.train_rewards.append(episode_reward)


def calculate_latent_overshooting(
    cfg,
    rssm,
    reward_model,
    actions,
    nonterminals,
    posterior_states,
    posterior_means,
    posterior_std_devs,
    rssm_beliefs,
    rewards,
    free_nats,
    device,
):
    if cfg.overshooting_kl_beta == 0:
        return torch.tensor(0.0, device=device)

    chunk_size = actions.shape[0] + 1
    B, state_size = posterior_states.shape[1], posterior_states.shape[2]

    overshooting_vars = []
    for t in range(1, chunk_size - 1):
        d = min(t + cfg.overshooting_distance, chunk_size - 1)
        t_ = t - 1
        pad_len = cfg.overshooting_distance - (d - t)
        seq_pad = (0, 0, 0, 0, 0, pad_len)
        overshooting_vars.append(
            (
                F.pad(actions[t:d], seq_pad),
                F.pad(nonterminals[t:d], seq_pad),
                F.pad(rewards[t:d], seq_pad[2:]),
                rssm_beliefs[t_],
                posterior_states[t_].detach(),
                F.pad(posterior_means[t:d].detach(), seq_pad),
                F.pad(posterior_std_devs[t:d].detach(), seq_pad, value=1),
                F.pad(torch.ones(d - t, B, state_size, device=device), seq_pad),
            )
        )

    overshooting_vars = tuple(zip(*overshooting_vars))

    prior_out = rssm(
        torch.cat(overshooting_vars[4], dim=0),
        torch.cat(overshooting_vars[0], dim=1),
        torch.cat(overshooting_vars[3], dim=0),
        None,
        torch.cat(overshooting_vars[1], dim=1),
    )

    seq_mask = torch.cat(overshooting_vars[7], dim=1)
    target_means = torch.cat(overshooting_vars[5], dim=1)
    target_stds = torch.cat(overshooting_vars[6], dim=1)

    kl = (
        kl_divergence(
            Normal(target_means, target_stds),
            Normal(prior_out.prior_means, prior_out.prior_std_devs),
        )
        * seq_mask
    ).sum(dim=2)
    total = (
        (1 / cfg.overshooting_distance)
        * cfg.overshooting_kl_beta
        * torch.max(kl, free_nats).mean(dim=(0, 1))
        * (chunk_size - 1)
    )

    if cfg.overshooting_reward_scale != 0:
        target_rewards = torch.cat(overshooting_vars[2], dim=1)
        pred_rewards = model_wrapper(reward_model, prior_out.det_hidden_states, prior_out.prior_states, trailing_dims=1)
        reward_mask = seq_mask[:, :, 0]
        total = total + (1 / cfg.overshooting_distance) * cfg.overshooting_reward_scale * F.mse_loss(
            pred_rewards * reward_mask, target_rewards, reduction="none"
        ).mean(dim=(0, 1)) * (chunk_size - 1)

    return total


def train_world_model(
    runs: int, cfg: DictConfig, rssm, decoder_model, reward_model, encoder, adam_optim, experience_replay, device
):
    free_nats = torch.full((1,), cfg.free_nats, dtype=torch.float32, device=device)
    losses = []
    for _ in tqdm(range(runs)):
        init_belief = torch.zeros(cfg.batch_size, cfg.belief_size, device=device)
        init_state = torch.zeros(cfg.batch_size, cfg.state_size, device=device)
        obs, actions, rewards, nonterminals = experience_replay.sample(cfg.batch_size, cfg.chunk_size)
        encoded_obs = model_wrapper(encoder, obs[1:])
        rssm_output: RSSMOutput = rssm(init_state, actions[:-1], init_belief, encoded_obs, nonterminals[:-1])
        predicted_reward = model_wrapper(
            reward_model, rssm_output.det_hidden_states, rssm_output.posterior_states, trailing_dims=1
        )

        posterior = Normal(rssm_output.posterior_means, rssm_output.posterior_std_devs)
        prior = Normal(rssm_output.prior_means, rssm_output.prior_std_devs)
        kl_loss = torch.max(kl_divergence(posterior, prior).sum(dim=-1), free_nats).mean()
        if cfg.global_kl_beta != 0:
            global_prior = Normal(torch.zeros_like(posterior.mean), torch.ones_like(posterior.stddev))
            kl_loss = kl_loss + cfg.global_kl_beta * kl_divergence(posterior, global_prior).sum(dim=-1).mean()
        decoded_obs = model_wrapper(
            decoder_model, rssm_output.det_hidden_states, rssm_output.posterior_states, trailing_dims=1
        )
        obs_loss = F.mse_loss(decoded_obs, obs[1:], reduction="none").sum((2, 3, 4)).mean()
        reward_loss = F.mse_loss(predicted_reward, rewards[:-1], reduction="none").mean()
        overshooting_loss = calculate_latent_overshooting(
            cfg,
            rssm,
            reward_model,
            actions[:-1],
            nonterminals[:-1],
            rssm_output.posterior_states,
            rssm_output.posterior_means,
            rssm_output.posterior_std_devs,
            rssm_output.det_hidden_states,
            rewards,
            free_nats,
            device,
        )
        adam_optim.zero_grad()
        (kl_loss + obs_loss + reward_loss + overshooting_loss).backward()
        nn.utils.clip_grad_norm_(adam_optim.param_groups[0]["params"], cfg.grad_clip_norm)
        adam_optim.step()
        losses.append([kl_loss.item(), obs_loss.item(), reward_loss.item(), overshooting_loss.item()])
    return losses


def _run_test_episode(cfg, device, env, rssm, encoder, planner):
    observation = env.reset()
    belief = torch.zeros(1, cfg.belief_size, device=device)
    state = torch.zeros(1, cfg.state_size, device=device)
    action = torch.zeros(1, env.action_size, device=device)
    episode_reward, frames = 0.0, []
    for _ in range(cfg.max_episode_length // cfg.action_repeat):
        belief, state, action, observation, reward, done = execute_one_run_with_planner(
            cfg, device, env, rssm, encoder, planner, action, observation, belief, state, explore=False
        )
        episode_reward += reward
        frames.append(env.render_frame())
        if done:
            break
    return episode_reward, frames


def test(cfg: DictConfig, rssm, encoder, planner, device, env, metrics: Metrics, results_dir: str, episode: int = 0):
    episode_rewards, pad = [], len(str(cfg.test_episodes))
    with torch.no_grad():
        for ep_idx in tqdm(range(cfg.test_episodes), desc="Testing"):
            reward, frames = _run_test_episode(cfg, device, env, rssm, encoder, planner)
            episode_rewards.append(reward)
            ep_str = str(ep_idx).zfill(pad)
            write_video(frames, f"test_episode_{ep_str}", results_dir)
            cv2.imwrite(os.path.join(results_dir, f"test_episode_{ep_str}.png"), frames[-1][:, :, ::-1])

    metrics.test_episodes.append(episode)
    metrics.test_rewards.append(episode_rewards)
    print(f"Average Test Reward: {sum(episode_rewards) / len(episode_rewards):.2f}")
    plot_metrics(metrics, results_dir)
    metrics.save(os.path.join(results_dir, "metrics.pt"))


def train(
    cfg: DictConfig,
    rssm,
    decoder_model,
    reward_model,
    encoder,
    adam_optim,
    planner,
    experience_replay,
    metrics: Metrics,
    device,
    env,
    results_dir: str,
    r2_prefix: str = "",
):
    for episode in tqdm(
        range(metrics.last_episode + 1, cfg.episodes + 1), total=cfg.episodes, initial=metrics.last_episode
    ):
        losses = train_world_model(
            cfg.collect_interval, cfg, rssm, decoder_model, reward_model, encoder, adam_optim, experience_replay, device
        )
        record_losses(metrics, losses)
        collect_with_planner(cfg, device, env, rssm, encoder, planner, experience_replay, metrics)
        plot_metrics(metrics, results_dir)
        if episode % cfg.test_interval == 0:
            test(cfg, rssm, encoder, planner, device, env, metrics, results_dir, episode)
        if episode % cfg.checkpoint_interval == 0:
            save_checkpoint(
                cfg,
                episode,
                rssm,
                decoder_model,
                reward_model,
                encoder,
                adam_optim,
                metrics,
                results_dir,
                r2_prefix=r2_prefix,
            )
        if cfg.experience_replay_interval and episode % cfg.experience_replay_interval == 0:
            save_experience_replay(cfg, episode, experience_replay, results_dir, r2_prefix=r2_prefix)


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    if cfg.test and not cfg.models:
        raise ValueError("Test mode requires a checkpoint: set cfg.models to a checkpoint path.")

    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    device = "cuda" if not cfg.disable_cuda and torch.cuda.is_available() else "cpu"
    env = make_env(
        cfg.env,
        seed=cfg.seed,
        max_episode_length=cfg.max_episode_length,
        action_repeat=cfg.action_repeat,
        bit_depth=cfg.bit_depth,
    )

    rssm, decoder_model, reward_model, encoder, adam_optim, planner = initialize_models(cfg, device, env)
    metrics = (
        load_checkpoint(cfg, device, rssm, decoder_model, reward_model, encoder, adam_optim)
        if cfg.models
        else Metrics()
    )

    if cfg.test:
        results_dir = os.path.join(
            hydra.utils.get_original_cwd(), "results", datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        )
        os.makedirs(results_dir, exist_ok=True)
        test(cfg, rssm, encoder, planner, device, env, metrics, results_dir, episode=metrics.last_episode)
    else:
        experience_replay = (
            ExperienceReplay.load(cfg.experience_replay_path, device)
            if cfg.experience_replay_path
            else collect_observations(cfg, device, env, metrics)
        )
        run_id = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        results_dir = os.path.join(hydra.utils.get_original_cwd(), "results", run_id)
        os.makedirs(results_dir, exist_ok=True)
        if cfg.r2_enabled:
            upload_config(cfg, run_id)
        train(
            cfg,
            rssm,
            decoder_model,
            reward_model,
            encoder,
            adam_optim,
            planner,
            experience_replay,
            metrics,
            device,
            env,
            results_dir,
            r2_prefix=run_id,
        )

    env.close()


if __name__ == "__main__":
    main()
