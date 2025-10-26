import argparse, numpy as np, matplotlib
from stable_baselines3 import SAC
from parking_env import ParkingEnvEasy, Cfg
import matplotlib.pyplot as plt
import math
import glob, os

def find_latest_checkpoint(base_dir="sac_parking/checkpoints"):
    files = glob.glob(os.path.join(base_dir, "ckpt_*_steps.zip"))
    if not files:
        raise FileNotFoundError(f"No checkpoints found in {base_dir}")
    files.sort(key=os.path.getmtime, reverse=True)
    return files[0]

def run(model_path, episodes=5, render=True, deterministic=True):
    cfg = Cfg(
        obstacles=(),
        parked_neighbors=True,
        goal_area=(15.0, 8.0, 17.5, 14.0),
        goal_theta=math.radians(90),
        goal_th_tol=math.radians(5),
        start_x_range=(10.0, 13.0),
        start_y_range=(8.0, 14.0),
        max_steps=300,
    )
    env = ParkingEnvEasy(cfg)
    model = SAC.load(model_path, env=env)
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
    p.add_argument("--no-render", action="store_true")
    p.add_argument("--stochastic", action="store_true")
    args = p.parse_args()

    if not args.model:
        try:
            args.model = find_latest_checkpoint()
            print(f"[Auto] Using latest checkpoint: {args.model}")
        except FileNotFoundError as e:
            raise SystemExit(f"No --model given and no checkpoints found. {e}")

    run(model_path=args.model, episodes=args.episodes, render=not args.no_render, deterministic=not args.stochastic)
