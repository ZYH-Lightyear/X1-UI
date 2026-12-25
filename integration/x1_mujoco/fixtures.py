"""Export only numeric replay inputs for a standalone simulator (no live frames)."""

import json
from scene import HERE
from planning import RUN, recorded_dispatch


def export():
    data = {}
    for n in range(151, 160):
        _, cmd, pkt = recorded_dispatch(n)
        data[str(n)] = dict(
            command={k: cmd[k] for k in ("arm", "xyz", "angles", "grip")},
            packet={k: pkt[k] for k in ("target_xyz", "target_quat", "q_ref")},
        )
    obs = json.loads((RUN / "rgb/observation.json").read_text())
    (HERE / "build" / "alignment.json").write_text(
        json.dumps(
            dict(
                dispatch=data,
                cameras={k: {"K": v["K"]} for k, v in obs["cameras"].items()},
                head_depth={"rect": obs["head_depth"]["rect"]},
            )
        )
    )


if __name__ == "__main__":
    export()
