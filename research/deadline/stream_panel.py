"""Native screen after a block of eight audits. No learning during evaluation."""

import base64
import copy
import hashlib
import time
from threading import Lock

import torch
from simple_opd_train import save_portable_checkpoint

from ssr_opd.pear import encode_action


def finish_panel(learner, create_env, env, pool, encoder, scratch, payload):
    if not learner.awaiting_panel:
        return None
    ids = range(10, 30)
    start = time.monotonic()
    current = learner.versions.active_version
    state = learner.versions.shadow_state()
    # Use the same host-side inference path as the active controller.
    shadow = copy.deepcopy(learner.spare)
    shadow.load_state_dict(learner.shadow.state_dict())
    shadow.eval()
    owner = Lock()

    @torch.no_grad()
    def episode(sim, model, trial):
        obs = sim.reset(trial)
        commands = []
        for _ in range(280):
            with owner:
                x = torch.from_numpy(encoder.encode(obs))
                action = model.deterministic_action_tensor(x.unsqueeze(0))[0].numpy()
                command = encode_action(action, clip=False)
            commands.append(command)
            obs, done, success = sim.step_macro_with_actor(command, actor="student")
            if done:
                return dict(success=success, commands=commands)
        raise RuntimeError("Incomplete validation")

    other = create_env()
    before, after = {}, {}
    for i in ids:
        a, b = (env, other) if i % 2 else (other, env)
        parent = pool.submit(episode, a, learner.active, i)
        child = pool.submit(episode, b, shadow, i)
        before[i], after[i] = parent.result(), child.result()
        print("validation", i, before[i]["success"], after[i]["success"], flush=True)
    learner.approve_native_panel(
        current,
        state,
        {i: r["success"] for i, r in before.items()},
        {i: r["success"] for i, r in after.items()},
        ids,
    )
    decision = learner.qualify()
    result = dict(
        parent=before, child=after, decision=decision, elapsed_seconds=time.monotonic() - start
    )
    if decision["verdict"] == "promote":
        path = scratch / "accepted.pt"
        save_portable_checkpoint(
            path,
            learner.active,
            payload["encoder_manifest"],
            label_count=payload["unique_labeled_states"],
            round_name="stream",
            objective="forward_kl",
            extra={"additional_audit_updates": learner.updates},
        )
        data = path.read_bytes()
        result["sha256"] = hashlib.sha256(data).hexdigest()
        result["checkpoint_base64"] = base64.b64encode(data).decode("ascii")
    return result
