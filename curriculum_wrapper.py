"""
Curriculum wrapper for Gymnasium-Robotics Fetch-style environments.

Supports two kinds of stage, applied at reset() time, both governed by the
same rejection-sampling loop: keep calling the environment's normal
reset() until the natural (pre-grasp) object-goal distance falls within
the stage's max_distance, with a max_resample_attempts cap.

  - "distance": returns that accepted reset as-is. This makes *placement*
    easier without touching how hard it is to *grasp* the object, since
    the object always still starts unheld on the table.

  - "grasped": additionally runs a scripted pick-up (move above the
    object, descend, close the gripper, lift) on top of the accepted
    reset, through the environment's real action interface, using
    env.unwrapped.step() directly so it bypasses the TimeLimit wrapper and
    doesn't consume any of the episode's step budget or get logged by
    Monitor (see _scripted_grasp's docstring for why -- and note this also
    means these setup steps are NOT seen by the learner: they never pass
    through the replay buffer). This isolates the "place" sub-skill from
    the "grasp" sub-skill, which -- for FetchPickAndPlace -- is the actual
    bottleneck: a small object-goal distance on its own doesn't make
    grasping any easier.

    Caveat: max_distance is enforced on the pre-grasp distance. Lifting
    during the scripted grasp shifts the object up by close to
    GRASP_LIFT_HEIGHT (0.10m), so the post-grasp object-goal distance the
    agent actually sees will drift somewhat from the configured bound.
    That's an accepted approximation in exchange for both stage kinds
    sharing one reset path -- it doesn't need to be exact, just roughly
    restrictive.

Implementation note: the "grasped" stage does reach into the underlying
MuJoCo model/data via env.unwrapped (to read site positions and drive the
scripted grasp). The "distance"-only path deliberately avoids this (see
the project's earlier design notes) by using rejection sampling on top of
the normal reset() instead of touching internals; "grasped" can't be done
that way since there's no natural distribution of "already holding the
object" episodes to reject-sample from, so it has to construct one.

Difficulty increases across stages as the agent's rolling success rate
crosses success_threshold, same progression logic for both stage kinds.
"""

from collections import deque
import warnings

import numpy as np
import gymnasium as gym


# Scripted-grasp tuning. These were validated empirically (20/20 successful
# grasps across seeds 0-19 on FetchPickAndPlace-v4) rather than derived from
# the model geometry -- direct MuJoCo state injection (teleporting the
# object into the gripper and forcing the fingers shut) was tried first and
# reliably flung the object away (it collides with the palm mesh before the
# fingers, and even with palm collision disabled the fingers never reliably
# caught it). Driving the gripper through its normal action interface avoids
# all of that by reusing the environment's own working grasp dynamics.
GRASP_HOVER_HEIGHT = 0.08
GRASP_LIFT_HEIGHT = 0.10
GRASP_MAX_STEPS_PER_PHASE = 40
GRASP_CLOSE_STEPS = 10
GRASP_POS_TOL = 0.01
GRASP_SUCCESS_LIFT_MARGIN = 0.05
GRASP_SUCCESS_HOLD_DISTANCE = 0.05
GRASP_MAX_ACTION_STEP = 0.05  # matches fetch_env._set_action's pos_ctrl *= 0.05


class CurriculumWrapper(gym.Wrapper):
    def __init__(
        self,
        env,
        stages,
        success_window_size=100,
        success_threshold=0.7,
        max_resample_attempts=100,
        min_episodes_before_advance=100,
    ):
        """
        Args:
            env: the Fetch-style Gymnasium environment to wrap (must expose
                dict observations with 'achieved_goal'/'desired_goal', and
                (for "grasped" stages) the Gymnasium-Robotics MujocoFetchEnv
                internals: env.unwrapped.{model,data,_utils,goal,_get_obs,
                _sample_goal}).
            stages: list of dicts, ascending difficulty order:
                {"mode": "distance" or "grasped", "max_distance": float or None}
                max_distance bounds the natural (pre-grasp) object-goal
                distance at reset(); None means "no restriction" and should
                only appear as the last stage's distance parameter.
            success_window_size: number of most recent episodes used to
                compute rolling success rate.
            success_threshold: rolling success rate required to advance to
                the next stage.
            max_resample_attempts: cap on rejection-sampling / scripted-grasp
                retries per reset(). If exceeded, uses the closest/last
                sample found and warns.
            min_episodes_before_advance: minimum episodes in the current
                stage before advancement is allowed (prevents advancing on a
                lucky short streak before the window is representative).
        """
        super().__init__(env)

        self._validate_stages(stages)
        self.stages = stages
        self.success_window_size = success_window_size
        self.success_threshold = success_threshold
        self.max_resample_attempts = max_resample_attempts
        self.min_episodes_before_advance = min_episodes_before_advance

        self.current_stage = 0
        self.success_window = deque(maxlen=success_window_size)
        self.episodes_in_current_stage = 0

        # History for logging/plotting: (episode_index, stage) so you can
        # later overlay stage transitions on your training curves.
        self.stage_history = []
        self._episode_count = 0

    @staticmethod
    def _validate_stages(stages):
        assert len(stages) > 0, "stages must be non-empty"
        for i, stage in enumerate(stages):
            mode = stage.get("mode")
            assert mode in ("distance", "grasped"), (
                f"stage {i}: mode must be 'distance' or 'grasped', got {mode!r}"
            )
            assert "max_distance" in stage, f"stage {i}: missing 'max_distance'"
            d = stage["max_distance"]
            assert d is None or d > 0, f"stage {i}: max_distance must be a positive float or None"

    @property
    def num_stages(self):
        return len(self.stages)

    @property
    def is_final_stage(self):
        return self.current_stage == self.num_stages - 1

    @staticmethod
    def _distance(a, b):
        return float(np.linalg.norm(a - b))

    def reset(self, **kwargs):
        stage = self.stages[self.current_stage]
        obs, info = self._reset_stage(stage, kwargs)
        self.stage_history.append((self._episode_count, self.current_stage))
        return obs, info

    def _reset_stage(self, stage, kwargs):
        max_dist = stage["max_distance"]
        grasp = stage["mode"] == "grasped"

        if max_dist is None:
            obs, info = self.env.reset(**kwargs)
            return self._maybe_grasp(obs, info, grasp)

        obs, info, dist = None, None, np.inf
        for attempt in range(self.max_resample_attempts):
            # Only pass seed on the very first attempt; reusing a seed on
            # every retry would make every attempt identical.
            reset_kwargs = kwargs if attempt == 0 else {
                k: v for k, v in kwargs.items() if k != "seed"
            }
            obs, info = self.env.reset(**reset_kwargs)
            dist = self._distance(obs["achieved_goal"], obs["desired_goal"])
            if dist <= max_dist:
                return self._maybe_grasp(obs, info, grasp)

        warnings.warn(
            f"CurriculumWrapper: could not sample within max_distance="
            f"{max_dist} for stage {self.current_stage} after "
            f"{self.max_resample_attempts} attempts. Using the last sample "
            f"found (distance={dist:.4f})."
        )
        return self._maybe_grasp(obs, info, grasp)

    def _maybe_grasp(self, obs, info, grasp):
        if not grasp:
            return obs, info

        unwrapped = self.env.unwrapped
        if not self._scripted_grasp(unwrapped):
            warnings.warn(
                f"CurriculumWrapper: scripted grasp failed to secure the "
                f"object for stage {self.current_stage}. Returning the "
                f"observation even though the object may not actually be held."
            )
        return unwrapped._get_obs(), info

    def _scripted_grasp(self, unwrapped):
        """Moves the gripper to the object, closes it, and lifts, using the
        environment's real action interface (bypassing TimeLimit/Monitor by
        stepping env.unwrapped directly). Returns whether the object ended
        up lifted off the table and held near the gripper.
        """
        utils = unwrapped._utils
        model, data = unwrapped.model, unwrapped.data

        def grip_pos():
            return utils.get_site_xpos(model, data, "robot0:grip").copy()

        def object_pos():
            return utils.get_site_xpos(model, data, "object0").copy()

        def move_to(target_xyz, gripper_ctrl, max_steps):
            for _ in range(max_steps):
                delta = target_xyz - grip_pos()
                if np.linalg.norm(delta) < GRASP_POS_TOL:
                    return
                action_xyz = np.clip(delta / GRASP_MAX_ACTION_STEP, -1.0, 1.0)
                action = np.array([*action_xyz, gripper_ctrl], dtype=np.float32)
                unwrapped.step(action)

        start_object_pos = object_pos()
        hover = start_object_pos + np.array([0.0, 0.0, GRASP_HOVER_HEIGHT])

        move_to(hover, gripper_ctrl=1.0, max_steps=GRASP_MAX_STEPS_PER_PHASE)
        move_to(start_object_pos, gripper_ctrl=1.0, max_steps=GRASP_MAX_STEPS_PER_PHASE)
        for _ in range(GRASP_CLOSE_STEPS):
            unwrapped.step(np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float32))
        lift = grip_pos() + np.array([0.0, 0.0, GRASP_LIFT_HEIGHT])
        move_to(lift, gripper_ctrl=-1.0, max_steps=GRASP_MAX_STEPS_PER_PHASE)

        final_object_pos = object_pos()
        lifted = final_object_pos[2] > start_object_pos[2] + GRASP_SUCCESS_LIFT_MARGIN
        held = self._distance(final_object_pos, grip_pos()) < GRASP_SUCCESS_HOLD_DISTANCE
        return lifted and held

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        if terminated or truncated:
            self._episode_count += 1
            self.episodes_in_current_stage += 1
            is_success = bool(info.get("is_success", False))
            self.success_window.append(is_success)
            self._maybe_advance_stage()

        return obs, reward, terminated, truncated, info

    def _maybe_advance_stage(self):
        if self.is_final_stage:
            return
        if self.episodes_in_current_stage < self.min_episodes_before_advance:
            return
        if len(self.success_window) < self.success_window_size:
            return

        rolling_success_rate = sum(self.success_window) / len(self.success_window)
        if rolling_success_rate >= self.success_threshold:
            self.current_stage += 1
            self.episodes_in_current_stage = 0
            self.success_window.clear()
            print(
                f"[CurriculumWrapper] Advanced to stage {self.current_stage} "
                f"({self.stages[self.current_stage]}) at episode {self._episode_count}"
            )

    def get_current_success_rate(self):
        if len(self.success_window) == 0:
            return None
        return sum(self.success_window) / len(self.success_window)
