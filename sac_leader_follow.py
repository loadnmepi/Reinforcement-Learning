import math
import os
from typing import Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from stable_baselines3 import SAC
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

import matplotlib
# WSL + X11 환경이면 필요시 backend 지정
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


class LeaderFollowerEnv(gym.Env):
    """
    2D 우주 공간에서:

    - 0번 사각형(리더): 직선 경로를 등속도로 이동 (환경이 자동 제어, 회전 없음)
    - 1번 사각형(에이전트): 회전 없이 2D에서 자유롭게 이동 (액션은 2D 가속도)
    - 목표: 0번과 일정 거리 d_target 유지 + 속도도 비슷하게 맞추기

    관측(observation):
        [p0x, p0y, v0x, v0y,  p1x, p1y, v1x, v1y]  (8차원)

    행동(action):
        [ax, ay]  (2차원, -1~1 범위, 내부에서 스케일링)

    종료:
        - time-limit (max_steps)만 사용, fail/terminal 없음
    """

    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, render_mode: Optional[str] = None):
        super().__init__()

        self.n_agents = 2
        self.state_dim_per_agent = 4  # [x, y, vx, vy]
        self.obs_dim = self.n_agents * self.state_dim_per_agent  # 8

        # 관측 공간
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.obs_dim,),
            dtype=np.float32,
        )

        # 행동 공간: 추종자의 (ax, ay)
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(2,),
            dtype=np.float32,
        )

        # --------- 물리 파라미터 ----------
        self.dt = 0.1

        # 리더 (0번) 설정: 직선 등속도
        self.leader_speed = 1.0
        self.leader_dir = np.array([1.0, 0.0], dtype=np.float32)  # x축 방향
        self.leader_vel = self.leader_speed * self.leader_dir

        # 추종자(1번) 속도 제한
        self.max_speed_follower = 2.0

        # 액션 스케일 (가속도)
        self.acc_scale = 1.0

        # 목표 거리 (리더와의 이상 거리)
        self.d_target = 2.0

        # 에피소드 길이
        self.max_steps = 300
        self.step_count = 0

        self.render_mode = render_mode
        self.state: Optional[np.ndarray] = None

        # 렌더링용
        self.fig = None
        self.ax = None
        self._closed = False

    # Gymnasium API: reset
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)

        # 리더 초기 위치: 원점 근처
        p0 = self.np_random.uniform(low=-1.0, high=1.0, size=(2,)).astype(np.float32)
        v0 = self.leader_vel.copy()  # 등속도

        # 추종자 초기 위치: 리더 근처 랜덤
        offset = self.np_random.uniform(low=-3.0, high=3.0, size=(2,)).astype(np.float32)
        p1 = p0 + offset
        v1 = self.np_random.normal(loc=0.0, scale=0.5, size=(2,)).astype(np.float32)

        self.state = np.concatenate([p0, v0, p1, v1], axis=0).astype(np.float32)
        self.step_count = 0
        self._closed = False

        obs = self.state.copy()
        info: dict = {}
        return obs, info

    # Gymnasium API: step
    def step(self, action: np.ndarray):
        if self._closed:
            # 창 닫힌 상태에서는 바로 종료
            obs = self.state.copy()
            return obs, 0.0, True, True, {}

        action = np.array(action, dtype=np.float32)
        action = np.clip(action, self.action_space.low, self.action_space.high)

        # 상태 펼치기
        p0 = self.state[0:2]
        v0 = self.state[2:4]
        p1 = self.state[4:6]
        v1 = self.state[6:8]

        # 0번(리더) 업데이트: 등속 직선
        v0 = self.leader_vel  # 항상 고정
        p0 = p0 + v0 * self.dt

        # 1번(추종자) 업데이트: 액션 = 가속도
        acc = action * self.acc_scale
        v1 = v1 + acc * self.dt

        # 속도 제한
        speed1 = np.linalg.norm(v1)
        if speed1 > self.max_speed_follower:
            v1 = v1 * (self.max_speed_follower / (speed1 + 1e-8))

        p1 = p1 + v1 * self.dt

        # 새 상태 저장
        self.state = np.concatenate([p0, v0, p1, v1], axis=0).astype(np.float32)

        # 리워드 계산
        reward = self._compute_reward()

        self.step_count += 1
        terminated = False  # 실패 조건 없음
        truncated = self.step_count >= self.max_steps

        obs = self.state.copy()
        info: dict = {}

        if self.render_mode == "human":
            self.render()

        return obs, reward, terminated, truncated, info

    def _compute_reward(self) -> float:
        p0 = self.state[0:2]
        v0 = self.state[2:4]
        p1 = self.state[4:6]
        v1 = self.state[6:8]

        # 1) 거리 리워드: d_target에 가까울수록 좋음
        d_vec = p1 - p0
        dist = np.linalg.norm(d_vec)
        dist_loss = (dist - self.d_target) ** 2

        # 2) 속도 매칭 리워드: v1 ≈ v0
        vel_diff = v1 - v0
        vel_loss = float(np.sum(vel_diff ** 2))

        # 가중치
        w_dist = 1.0
        w_vel = 0.1

        total_loss = w_dist * dist_loss + w_vel * vel_loss

        # 기본 살아있기 보상
        living_reward = 0.1

        reward = living_reward - total_loss
        return float(reward)

    # 시각화
    def render(self):
        if self.render_mode != "human":
            return

        # 창이 이미 닫혔으면 종료
        if self.fig is not None and not plt.fignum_exists(self.fig.number):
            self._closed = True
            return

        p0 = self.state[0:2]
        p1 = self.state[4:6]
        v0 = self.state[2:4]
        v1 = self.state[6:8]

        if self.fig is None or self.ax is None:
            plt.ion()
            self.fig, self.ax = plt.subplots(figsize=(8, 6))
            self.ax.set_aspect("equal", adjustable="box")

        if not plt.fignum_exists(self.fig.number):
            self._closed = True
            return

        self.ax.clear()
        self.ax.set_aspect("equal", adjustable="box")

        # 카메라는 리더(p0) 중심으로 따라감
        cam_x, cam_y = p0
        view_half_width = 6.0
        view_half_height = 4.0
        self.ax.set_xlim(cam_x - view_half_width, cam_x + view_half_width)
        self.ax.set_ylim(cam_y - view_half_height, cam_y + view_half_height)

        self.ax.set_xlabel("X")
        self.ax.set_ylabel("Y")
        self.ax.set_title("Leader-Follower Formation (SAC)")

        # 리더 사각형 (0번) - 초록색
        size = 0.5
        leader_rect = Rectangle(
            (p0[0] - size / 2, p0[1] - size / 2),
            size,
            size,
            fill=False,
            edgecolor="C2",
            linewidth=2,
        )
        self.ax.add_patch(leader_rect)
        self.ax.text(p0[0], p0[1], "0", color="C2",
                     ha="center", va="center", fontsize=10)

        # 추종자 사각형 (1번) - 파란색
        follower_rect = Rectangle(
            (p1[0] - size / 2, p1[1] - size / 2),
            size,
            size,
            fill=False,
            edgecolor="C0",
            linewidth=2,
        )
        self.ax.add_patch(follower_rect)
        self.ax.text(p1[0], p1[1], "1", color="C0",
                     ha="center", va="center", fontsize=10)

        # 속도 벡터 표시
        self.ax.arrow(
            p0[0], p0[1], v0[0], v0[1],
            head_width=0.2, length_includes_head=True, color="C2", alpha=0.7
        )
        self.ax.arrow(
            p1[0], p1[1], v1[0], v1[1],
            head_width=0.2, length_includes_head=True, color="C0", alpha=0.7
        )

        # 연결선 & 목표 거리 원 (시각적 참고)
        self.ax.plot([p0[0], p1[0]], [p0[1], p1[1]], "k--", alpha=0.3)
        circle = plt.Circle(
            (p0[0], p0[1]),
            self.d_target,
            color="gray",
            fill=False,
            linestyle=":",
            alpha=0.4,
        )
        self.ax.add_patch(circle)

        plt.pause(0.001)

    def close(self):
        self._closed = True
        if self.fig is not None:
            plt.ioff()
            plt.close(self.fig)
            self.fig = None
            self.ax = None


class PreviewCallback(BaseCallback):
    """
    학습 중 일정 스텝마다 별도의 환경을 열어
    현재 정책으로 따라가기 동작이 잘 되는지 GUI로 미리 보기.

    A 옵션:
    - preview_freq = 10_000
    - steps_per_preview = 200
    """

    def __init__(self, preview_freq: int = 10_000, steps_per_preview: int = 200, verbose: int = 1):
        super().__init__(verbose)
        self.preview_freq = preview_freq
        self.steps_per_preview = steps_per_preview

    def _on_step(self) -> bool:
        # 지정된 step마다 preview 실행
        if self.n_calls > 0 and self.n_calls % self.preview_freq == 0:
            if self.verbose > 0:
                print(f"\n[PREVIEW] {self.n_calls} steps 진행 시각화 시작")

            env = LeaderFollowerEnv(render_mode="human")
            obs, info = env.reset()
            total_reward = 0.0
            step = 0

            while step < self.steps_per_preview:
                if env._closed:
                    if self.verbose > 0:
                        print("[PREVIEW] 창 닫힘 → 프리뷰 중단")
                    break

                action, _ = self.model.predict(obs, deterministic=True)
                obs, reward, done, truncated, info = env.step(action)
                total_reward += reward
                step += 1

            env.close()
            if self.verbose > 0:
                print(f"[PREVIEW] 종료 reward ≈ {total_reward:.2f}\n")

        return True


def train_sac(
    total_timesteps: int = 300_000,
    log_dir: str = "./logs_leader_follower_sac",
    model_dir: str = "./models_leader_follower_sac",
):
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(model_dir, exist_ok=True)

    env = LeaderFollowerEnv(render_mode=None)
    monitor_path = os.path.join(log_dir, "monitor.csv")
    env = Monitor(env, filename=monitor_path)

    model = SAC(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        buffer_size=200_000,
        batch_size=256,
        tau=0.02,
        gamma=0.99,
        train_freq=(1, "step"),
        gradient_steps=2,
        ent_coef="auto",
        verbose=1,
        tensorboard_log=log_dir,
        device="cpu",
    )

    # A 옵션: 10,000 step마다 200 step 프리뷰
    preview_callback = PreviewCallback(
        preview_freq=10_000,
        steps_per_preview=200,
        verbose=1,
    )
    callback = CallbackList([preview_callback])

    try:
        model.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            log_interval=10,
            progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\n[INFO] Training interrupted, saving current model...")
        interrupt_path = os.path.join(model_dir, "leader_follower_sac_interrupt")
        model.save(interrupt_path)
        print(f"[INFO] Interrupted model saved to: {interrupt_path}")

    final_path = os.path.join(model_dir, "leader_follower_sac_final")
    model.save(final_path)
    env.close()
    print(f"[INFO] Training finished. Final model saved to: {final_path}")


def run_trained(
    model_path: str,
    n_episodes: int = 3,
):
    env = LeaderFollowerEnv(render_mode="human")
    model = SAC.load(model_path, env=env)

    for ep in range(n_episodes):
        if env._closed:
            break

        obs, info = env.reset()
        done = False
        truncated = False
        ep_reward = 0.0

        while not (done or truncated):
            if env._closed:
                break

            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, info = env.step(action)
            ep_reward += reward

        if env._closed:
            print(f"[Episode {ep+1}] stopped by window close")
            break
        else:
            print(f"[Episode {ep+1}] total reward = {ep_reward:.2f}")

    env.close()


if __name__ == "__main__":
    # 1) 학습할 때:
    #train_sac(total_timesteps=300_000)

    # 2) 학습된 모델 시각화만 보고 싶을 때:
     run_trained(
         model_path="./models_leader_follower_sac/leader_follower_sac_final",
         n_episodes=3,
     )
    #pass
