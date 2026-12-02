"""Read-only native progress metrics, kept outside teacher/student observations."""
import numpy as np


class NativeProgress:
    def __init__(self, environment, target, observation):
        self.env = environment
        if target == "task_object":
            names = [n for n in environment.obj_of_interest if n != "basket_1"]
            if len(names) != 1:
                raise ValueError("Progress metrics require one official target object")
            target = names[0]
        if (target not in environment.obj_of_interest
                or "basket_1" not in environment.obj_of_interest):
            raise ValueError("Progress target differs from the official task")
        self.target = target
        self.obj = environment.objects_dict[target]
        self.frames, self.first_close = [], None
        self.record(observation)

    def record(self, observation):
        env = self.env
        self.frames.append(dict(
            obj=env.sim.data.body_xpos[env.obj_body_id[self.target]].copy(),
            basket=env.sim.data.body_xpos[env.obj_body_id["basket_1"]].copy(),
            eef=np.asarray(observation["robot0_eef_pos"]).copy(),
            grasp=bool(env._check_grasp(env.robots[0].gripper, self.obj))))

    def close_boundary(self, action, start, end):
        if self.first_close is None and action["gripper"]["width"] < 0:
            self.first_close = (start, end)

    def summary(self):
        obj = np.asarray([x["obj"] for x in self.frames])
        basket = np.asarray([x["basket"] for x in self.frames])
        eef = np.asarray([x["eef"] for x in self.frames])
        grasp = np.asarray([x["grasp"] for x in self.frames])
        lifted = grasp & (obj[:, 2] - obj[0, 2] >= .02)
        longest = current = 0
        for value in lifted[1:]:
            current = current + 1 if value else 0
            longest = max(longest, current)
        gap = np.linalg.norm(obj[:, :2] - basket[:, :2], axis=1)
        close = None
        if self.first_close is not None:
            start, end = self.first_close
            delta = eef[start:end+1] - obj[start:end+1]
            close = dict(before_native_step=start, after_native_step=end,
                before_xy_gap_cm=float(np.linalg.norm(delta[0, :2])*100),
                before_abs_z_gap_cm=float(abs(delta[0, 2])*100),
                min_xy_gap_during_close_cm=float(np.linalg.norm(delta[:, :2], axis=1).min()*100),
                min_abs_z_gap_during_close_cm=float(abs(delta[:, 2]).min()*100))
        return dict(target_object=self.target, native_frames=len(self.frames),
            sustained_lift_achieved=longest >= 5, longest_lifted_grasp_steps=longest,
            first_close=close, min_object_basket_xy_cm=float(gap.min()*100),
            max_lift_cm=float((obj[:, 2]-obj[0, 2]).max()*100),
            definition="Bilateral finger contact and >=2 cm lift sustained for >=5 native steps",
            privileged_state_use="Evaluation only; excluded from policy and teacher observations")
