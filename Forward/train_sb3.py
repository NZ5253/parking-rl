import os, glob, torch, argparse
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import EvalCallback, CheckpointCallback, BaseCallback
from parking_env import ParkingEnvEasy, Cfg
import numpy as np

class SuccessRateCallback(BaseCallback):
    def __init__(self, check_freq=10000, verbose=0):
        super().__init__(verbose); self.check_freq = check_freq; self.successes = []
    def _on_step(self) -> bool:
        info = self.locals.get("infos", [{}])[-1]
        if "success" in info and info["success"]: self.successes.append(1)
        if self.n_calls % self.check_freq == 0 and self.verbose > 0:
            sr = np.mean(self.successes[-100:]) if self.successes else 0.0
            print(f"[{self.n_calls}] rolling success rate (last 100): {sr:.2f}")
        return True

def make_env(seed=0, difficulty=0):
    cfg = Cfg()
    env = ParkingEnvEasy(cfg)
    env.set_difficulty(difficulty)
    env.reset(seed=seed)
    return env

def ensure_dir(path: str): os.makedirs(path, exist_ok=True)
def latest_file(pattern: str):
    files = glob.glob(pattern); 
    if not files: return None
    files.sort(key=os.path.getmtime, reverse=True); 
    return files[0]

def try_resume(out_dir: str):
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    latest_ckpt = latest_file(os.path.join(ckpt_dir, "*.zip"))
    if latest_ckpt: print(f"[RESUME] Using latest checkpoint: {latest_ckpt}"); return latest_ckpt
    best = os.path.join(out_dir, "best_model.zip")
    if os.path.exists(best): print(f"[RESUME] Using best model: {best}"); return best
    final = os.path.join(out_dir, "final_model.zip")
    if os.path.exists(final): print(f"[RESUME] Using final model: {final}"); return final
    return None

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.999)
    p.add_argument("--difficulty", type=int, default=0)
    p.add_argument("--out", type=str, default="ppo_parking")
    p.add_argument("--ckpt-every", type=int, default=50_000)
    p.add_argument("--vec", choices=["dummy", "subproc"], default="dummy")
    p.add_argument("--n-envs", type=int, default=16)
    p.add_argument("--no-resume", action="store_true")
    args = p.parse_args()

    ensure_dir(args.out); ckpt_dir = os.path.join(args.out, "checkpoints"); ensure_dir(ckpt_dir)

    def env_fn_factory(s):
        def fn(): return Monitor(make_env(seed=s, difficulty=args.difficulty))
        return fn

    if args.vec == "subproc" and args.n_envs > 1:
        env = SubprocVecEnv([env_fn_factory(args.seed + i) for i in range(args.n_envs)])
        eval_env = DummyVecEnv([env_fn_factory(args.seed + 123)])
    else:
        env = DummyVecEnv([env_fn_factory(args.seed)])
        eval_env = DummyVecEnv([env_fn_factory(args.seed + 123)])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Using device: {device}")
    resume_path = None if args.no_resume else try_resume(args.out)
    if resume_path:
        print("[INFO] Loading model from:", resume_path)
        model = PPO.load(resume_path, env=env, device="cpu")
        model.learning_rate = args.lr; model.gamma = args.gamma
    else:
        print("[INFO] Starting fresh model")
        model = PPO("MlpPolicy", env, learning_rate=args.lr, gamma=args.gamma, n_steps=2048, batch_size=256, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, verbose=1, tensorboard_log=args.out, device="cpu")

    eval_cb = EvalCallback(eval_env, best_model_save_path=args.out, log_path=args.out, eval_freq=10_000, n_eval_episodes=10, deterministic=False, render=False)
    ckpt_cb = CheckpointCallback(save_freq=max(1, args.ckpt_every // max(1, args.n_envs)), save_path=ckpt_dir, name_prefix="ckpt", save_replay_buffer=False, save_vecnormalize=False)
    succ_cb = SuccessRateCallback(check_freq=10_000, verbose=1)

    model.learn(total_timesteps=args.timesteps, callback=[eval_cb, ckpt_cb, succ_cb])
    final_path = os.path.join(args.out, "final_model"); model.save(final_path); print("Saved:", final_path)

if __name__ == "__main__":
    main()
