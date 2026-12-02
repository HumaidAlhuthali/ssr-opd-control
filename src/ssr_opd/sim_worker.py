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
                from ssr_opd.robot_sim import RobotSimulation, environment_class

                if request["command"] == "reset":
                    if environment is not None and backend == "persistent":
                        environment.close()
                    backend = request.get("backend", "replay")
                    history = []
                    if backend == "persistent":
                        environment = RobotSimulation(
                            request["suite"],
                            request["task_id"],
                            request["trial_id"],
                            request.get("record_path"),
                            progress_target=request.get("progress_target"),
                        )
                        result = environment.result()
                    else:
                        environment = environment_class()(
                            request["suite"], request["task_id"], request["trial_id"]
                        )
                        result = environment.rollout(history, None)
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
