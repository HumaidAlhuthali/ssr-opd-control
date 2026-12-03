"""Run under PEAR's simulator Python. Stdout is exclusively line-delimited RPC."""

import base64
import io
import json
import sys
import traceback
from contextlib import redirect_stdout


def main():
    wire = sys.stdout
    environment, history = None, []
    backend = "replay"
    for line in sys.stdin:
        try:
            request = json.loads(line)
            with redirect_stdout(sys.stderr):
                from ssr_opd.robot_sim import (
                    FRESH_BASE, RobotSimulation, environment_class, make_fresh_starts, sim_state, use_fresh_starts)

                if request["command"] == "reset":
                    if environment is not None and backend == "persistent":
                        environment.close()
                        environment = None
                    backend = request.get("backend", "replay")
                    history = []
                    fresh = request.get("fresh_starts") if request["trial_id"] >= FRESH_BASE else None
                    if request["trial_id"] >= FRESH_BASE and not fresh:
                        raise ValueError(f"start {request['trial_id']} needs a fresh_starts file")
                    if fresh or request.get("fresh_starts"):
                        use_fresh_starts(fresh)          # None for 0-49: LIBERO's own layouts, untouched
                    if request.get("native_step_limit") and backend != "persistent":
                        raise ValueError("native_step_limit needs the persistent backend")
                    if backend == "persistent":
                        environment = RobotSimulation(
                            request["suite"],
                            request["task_id"],
                            request["trial_id"],
                            request.get("record_path"),
                            progress_target=request.get("progress_target"),
                            native_step_limit=request.get("native_step_limit"),
                        )
                        result = environment.result()
                    else:
                        environment = environment_class()(
                            request["suite"], request["task_id"], request["trial_id"]
                        )
                        result = environment.rollout(history, None)
                elif request["command"] == "make_fresh_starts":
                    states = make_fresh_starts(request["suite"], request["task_id"], request["seeds"])
                    import numpy as np
                    np.save(request["out"], states)
                    result = dict(images=None, shape=list(states.shape))
                elif request["command"] == "layout" and environment is not None and backend == "persistent":
                    result = dict(images=None, state=sim_state(environment.env).tolist())
                elif request["command"] == "step" and environment is not None:
                    if backend == "persistent":
                        result = environment.step(request["action"])
                    else:
                        result = environment.rollout(history, request["action"])
                        history.extend(result["actions"])
                else:
                    raise ValueError("Reset before stepping")
                if result["images"] is not None:
                    images = []
                    for image in result["images"]:
                        buffer = io.BytesIO()
                        image.save(buffer, format="PNG")
                        images.append(base64.b64encode(buffer.getvalue()).decode("ascii"))
                    result["images"] = images
            wire.write(json.dumps(result) + "\n")
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            wire.write(json.dumps({"error": str(exc)}) + "\n")
        wire.flush()
    if environment is not None and backend == "persistent":
        with redirect_stdout(sys.stderr):
            environment.close()


if __name__ == "__main__":
    main()
