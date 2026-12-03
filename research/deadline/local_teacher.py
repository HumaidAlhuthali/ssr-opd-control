import time

import torch
from colocate import prompt
from teacher_mailbox import Reply

from ssr_opd.pear import decode_action, decode_macro_action


def paused_teacher(teacher, processor):
    class PausedTeacher:
        """Exactly one synchronous response per episode. Physics waits at this boundary."""

        def __init__(self):
            self.record = None
            self.reply = None

        def submit(self, frame, obs, features):
            if self.record is not None or frame[1] == 0:
                return False
            started = time.monotonic()
            inputs = prompt(processor, obs.context)
            with torch.inference_mode():
                result = teacher.generate(**inputs, do_sample=False, max_new_tokens=220)
            generated = processor.decode(
                result[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
            )
            self.record = dict(
                frame=list(frame), text=generated, seconds=time.monotonic() - started
            )
            try:
                command = decode_macro_action(generated)
                target = torch.from_numpy(decode_action(generated)).unsqueeze(0)
                self.reply = Reply(frame, features.clone(), [command], target)
            except (KeyError, ValueError, TypeError, IndexError):
                self.record["invalid"] = True
            return True

        def poll(self):
            reply, self.reply = self.reply, None
            return reply

    return PausedTeacher
