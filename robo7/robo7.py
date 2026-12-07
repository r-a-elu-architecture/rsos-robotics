#!/usr/bin/env python3
"""ROBO7: ROBO6 unchanged (robo6.py imported) except the sag correction, now gated by the encoders' own noise map: per joint, the running
mean and spread of (encoder reading - command) while settled; the command is corrected only by the part of the mean offset that exceeds
2 x its uncertainty (spread / sqrt(n)); below that the offset is treated as noise and not read. Both arms get the same gated correction."""
import json, math, os, sys
import numpy as np
D = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [os.path.join(D, "robo5"), os.path.join(D, "robo6")]
import robo5 as R5, robo6 as R6
FL = R5.FL

class GatedSag:
    def __init__(s): s.n = 0; s.m = np.zeros(3); s.v = np.zeros(3); s.off = np.zeros(3)
    def update(s, q_read, cmd, qvel_est):
        if qvel_est >= 0.2: return
        x = q_read - cmd; s.n += 1; dm = x - s.m; s.m = s.m + dm / s.n; s.v = s.v + dm * (x - s.m); FL[0] += 15
        if s.n >= 3:
            u = 2 * np.sqrt(s.v / (s.n - 1)) / math.sqrt(s.n)
            s.off = np.sign(s.m) * np.maximum(np.abs(s.m) - u, 0.0)
    def corr(s, cmd): return cmd - s.off

class RSOS7(R6.RSOS6):
    def __init__(s, prior=None): super().__init__(prior); s.sag = GatedSag()
class FIELD7(R6.FIELD6):
    def __init__(s, prior=None): super().__init__(prior); s.sag = GatedSag()

def main():
    T = R5.targets_set(); A, B = range(0, 100), range(100, 200); out = {"law_table": {}, "rows": []}
    for sq, st in ((0, 0), (0.005, 0.005), (0.01, 0.01), (0.02, 0.02)):
        out["law_table"][f"{st}"] = max(3, math.ceil((st / R6.TOL) ** 2)); prior = R5.noise_map(sq, st, A, T, 7) if st else None
        row = {"noise": f"{sq}/{st}", "law_predicted_reads": out["law_table"][f"{st}"], "rsos7_A": R6.run(lambda: RSOS7(), sq, st, A, T, 7),
               "rsos7_B_shared": R6.run(lambda: RSOS7(prior), sq, st, B, T, 7), "field7_B": R6.run(lambda: FIELD7(), sq, st, B, T, 7)}
        out["rows"].append(row)
        print(row["noise"], "law", row["law_predicted_reads"], {k: (v["success"], v["camera_reads_per_step_permille"], v["flops_per_step"], v["jitter_mean"], v["reads_to_certainty_median"]) for k, v in row.items() if isinstance(v, dict)}, flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"RESULT_{sys.argv[1] if len(sys.argv) > 1 else 'local'}.json"), "w"), indent=1)

if __name__ == "__main__": main()
