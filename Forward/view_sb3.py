import argparse, numpy as np, matplotlib
from stable_baselines3 import PPO
from parking_env import ParkingEnvEasy, Cfg
import matplotlib.pyplot as plt
import glob, os

def find_latest_checkpoint(base_dir="ppo_parking/checkpoints"):
    files = glob.glob(os.path.join(base_dir, "ckpt_*_steps.zip"))
    if not files:
        raise FileNotFoundError(f"No checkpoints found in {base_dir}")
    files.sort(key=os.path.getmtime, reverse=True)
    return files[0]

def run(model_path, episodes=5, difficulty=0, render=True, deterministic=True):
    cfg = Cfg()
    env = ParkingEnvEasy(cfg)
    env.set_difficulty(difficulty)
    model = PPO.load(model_path)
    stats = {"success": 0, "collisions": 0, "avg_return": 0.0}
    for ep in range(episodes):
        obs, _ = env.reset(seed=ep)
        done = False; trunc = False; ep_ret = 0.0
        while not (done or trunc):
            action, _ = model.predict(obs, deterministic=deterministic)
            obs, rew, done, trunc, info = env.step(action)
            ep_ret += rew
            if render:
                ax = env.render(); plt.pause(0.001)
        stats["avg_return"] += ep_ret / episodes
        if info.get("success"): stats["success"] += 1
        if info.get("collision_neighbor") or info.get("collision_bounds"): stats["collisions"] += 1
        print(f"Episode {ep+1}: return={ep_ret:.1f}, success={bool(info.get('success'))}, collision_neighbor={bool(info.get('collision_neighbor'))}, collision_bounds={bool(info.get('collision_bounds'))}")
    print("\n==== Summary ====")
    print(f"Successes: {stats['success']} / {episodes}")
    print(f"Collisions: {stats['collisions']} / {episodes}")
    print(f"Avg return: {stats['avg_return']:.1f}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=None)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--difficulty", type=int, default=0)
    p.add_argument("--no-render", action="store_true")
    p.add_argument("--stochastic", action="store_true")
    args = p.parse_args()
    if not args.model:
        try:
            args.model = find_latest_checkpoint()
            print(f"[Auto] Using latest checkpoint: {args.model}")
        except FileNotFoundError as e:
            raise SystemExit(f"No --model given and no checkpoints found. {e}")

    run(model_path=args.model, episodes=args.episodes, difficulty=args.difficulty, render=not args.no_render, deterministic=not args.stochastic)
