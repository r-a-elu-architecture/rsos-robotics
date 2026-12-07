#!/usr/bin/env python3
"""ROBO5: a 3-joint arm in the MuJoCo physics simulator (free, open source) reaches targets with noisy sensors. Simulation; $0; no model.
ARM      base yaw + shoulder pitch + elbow pitch, links 0.40 m and 0.35 m, position actuators, physics at 500 Hz, control at 50 Hz.
TASK     200 targets in the reachable workspace (seeded); success = end effector within 2 cm of the target with joint speed below 0.15 rad/s, within
         4 s (200 control steps). Sensors each control step: joint encoders (noise sigma_q rad) and a target camera (noise sigma_t m).
         Noise levels: (sigma_q, sigma_t) = (0, 0), (0.005, 0.005), (0.01, 0.01), (0.02, 0.02).
FIELD    the field's standard reaching control in its strong form: every step re-solve damped-least-squares IK toward the target
         reading (warm-started from the current command), command a step toward it (clip 0.1 rad).
FIELD+F  the same with the running mean of the target readings (the field's standard filtering for a static target).
RSOS5    structure, not raw readings: the target is static, so its estimate is the running mean of every reading; the noise map gives
         its uncertainty u; the arm's own state is its COMMANDED joint vector (position actuators track it; no encoder noise enters).
         It plans the whole joint path once (solving IK on its own model), executes blind, reads the camera only on the first 3 steps
         and then every 5th step, and replans only when the target estimate moves by more than 2u. Near the end it reads every step.
SHARED   robot B (last 100 targets) starts from robot A's noise map (first 100 targets).
METERS   success · time to success · camera reads per step · joint path length (rad; motion caused by noise is wasted energy) ·
         command jitter (sum of |change of command direction|) · floating-point operations per control step (an estimate counted per call of FK, Jacobian and solve).
The field's strongest controllers for reaching also include model-predictive control; it is not run here (stated as information)."""
import json, math, os, random, sys
import numpy as np, mujoco
XML = """<mujoco><option timestep="0.002" gravity="0 0 -9.81"/><worldbody><body name="base"><joint name="yaw" type="hinge" axis="0 0 1" damping="2"/>
<geom type="cylinder" size="0.05 0.05"/><body name="upper" pos="0 0 0.05"><joint name="sh" type="hinge" axis="0 1 0" damping="2"/>
<geom type="capsule" fromto="0 0 0 0.40 0 0" size="0.03" mass="1"/><body name="fore" pos="0.40 0 0"><joint name="el" type="hinge" axis="0 1 0" damping="1"/>
<geom type="capsule" fromto="0 0 0 0.35 0 0" size="0.025" mass="0.6"/><site name="ee" pos="0.35 0 0" size="0.01"/></body></body></body></worldbody>
<actuator><position joint="yaw" kp="200"/><position joint="sh" kp="200"/><position joint="el" kp="120"/></actuator></mujoco>"""
FL = [0]
M = mujoco.MjModel.from_xml_string(XML)

def fk(q, d):
    d.qpos[:] = q; mujoco.mj_kinematics(M, d); return d.site_xpos[0].copy()
def jac(q, d):
    d.qpos[:] = q; mujoco.mj_kinematics(M, d); mujoco.mj_comPos(M, d); J = np.zeros((3, 3)); mujoco.mj_jacSite(M, d, J, None, 0); return J
def dls(q, e, d, lam=0.05):
    J = jac(q, d); FL[0] += 2 * 27 + 27 + 30 + 9; return J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(3), e)
def ik(q, t, d, iters=60):
    q = q.copy()
    for _ in range(iters):
        e = t - fk(q, d); FL[0] += 30
        if np.linalg.norm(e) < 1e-4: break
        q += np.clip(dls(q, e, d), -0.2, 0.2)
    return q

class Field:
    """The field's standard reaching control, in its strong form: every step, re-solve IK toward the target reading (warm-started from
    the current command, 10 damped-least-squares iterations) and command a step toward it (clip 0.1 rad). FIELD+F: the same with the
    target's running mean (the field's standard filtering for a static target)."""
    def __init__(s, filt): s.f = filt; s.n = 0; s.t = None
    def act(s, q_read, t_read, cmd, d):
        if s.f: s.n += 1; s.t = t_read.copy() if s.t is None else s.t + (t_read - s.t) / s.n; t = s.t; FL[0] += 6
        else: t = t_read
        goal = ik(cmd, t, d, iters=10); return cmd + np.clip(goal - cmd, -0.1, 0.1), 1

class RSOS5:
    def __init__(s, prior=None): s.n = 0; s.t = None; s.v = np.zeros(3); s.prior = prior; s.plan = []; s.ref = None; s.k = 0
    def unc(s):
        if s.prior is not None: return s.prior / math.sqrt(max(1, s.n))
        return 0.0 if s.n < 2 else float(np.sqrt(s.v.max() / (s.n - 1)) / math.sqrt(s.n))
    def act(s, q_read, t_read, cmd, d):
        near = not s.plan or len(s.plan) <= 3
        read = s.k < 3 or s.k % 5 == 0 or near; s.k += 1
        if read:
            s.n += 1
            if s.t is None: s.t = t_read.copy()
            else: dt = t_read - s.t; s.t = s.t + dt / s.n; s.v += dt * (t_read - s.t)
            FL[0] += 12; u = 2 * s.unc()
            if s.ref is None or np.abs(s.t - s.ref).max() > u:
                s.ref = s.t.copy(); goal = ik(cmd, s.t, d); steps = int(max(4, math.ceil(np.abs(goal - cmd).max() / 0.1)))
                s.plan = [cmd + (goal - cmd) * (i + 1) / steps for i in range(steps)]
        nxt = s.plan.pop(0) if s.plan else cmd
        return nxt, int(read)

def episode(ctrl, target, sq, st, ng, d, sim):
    mujoco.mj_resetData(M, sim); sim.qpos[:] = [0.0, -0.6, 1.2]; cmd = sim.qpos.copy(); sim.ctrl[:] = cmd; mujoco.mj_forward(M, sim)
    reads = flops = 0; path = jit = 0.0; prev_dir = None
    for k in range(200):
        ee = sim.site_xpos[0].copy(); v = np.linalg.norm(sim.qvel)
        if np.linalg.norm(ee - target) < 0.02 and v < 0.05 * 3: return {"ok": 1, "steps": k, "reads": reads, "flops": flops, "path": path, "jitter": jit}
        q_read = sim.qpos + ng.normal(0, sq, 3) if sq else sim.qpos.copy(); t_read = target + ng.normal(0, st, 3) if st else target.copy()
        FL[0] = 0; new, r = ctrl.act(q_read, t_read, cmd, d); flops += FL[0]; reads += r
        step = new - cmd; nrm = np.linalg.norm(step)
        if nrm > 1e-9:
            dirv = step / nrm
            if prev_dir is not None: jit += float(np.linalg.norm(dirv - prev_dir))
            prev_dir = dirv
        path += float(np.abs(step).sum()); cmd = new; sim.ctrl[:] = cmd
        for _ in range(10): mujoco.mj_step(M, sim)
    return {"ok": 0, "steps": 200, "reads": reads, "flops": flops, "path": path, "jitter": jit}

def run(make, sq, st, idx, targets, seed):
    ng = np.random.default_rng([seed, int(sq * 1e4), int(st * 1e4)]); d = mujoco.MjData(M); sim = mujoco.MjData(M); res = []
    for i in idx:
        res.append(episode(make(), targets[i], sq, st, ng, d, sim))
    S = sum(r["steps"] for r in res); okr = [r for r in res if r["ok"]]
    return {"episodes": len(res), "success": len(okr), "median_steps_success": sorted(r["steps"] for r in okr)[len(okr) // 2] if okr else None,
            "reads_per_step_permille": 1000 * sum(r["reads"] for r in res) // max(1, S), "flops_per_step": sum(r["flops"] for r in res) // max(1, S),
            "joint_path_rad_mean": round(sum(r["path"] for r in res) / len(res), 4), "jitter_mean": round(sum(r["jitter"] for r in res) / len(res), 4)}

def targets_set():
    g = random.Random("targets"); d = mujoco.MjData(M); out = []
    while len(out) < 200:
        q = np.array([g.uniform(-2.5, 2.5), g.uniform(-1.2, 0.2), g.uniform(0.3, 2.2)]); p = fk(q, d)
        if p[2] > 0.02: out.append(p)
    return out

def noise_map(sq, st, idx, targets, seed):
    ng = np.random.default_rng([seed, int(sq * 1e4), int(st * 1e4), 99]); sig = []
    for i in idx:
        r = np.array([targets[i] + ng.normal(0, st, 3) for _ in range(10)]); sig.append(float(r.std(axis=0, ddof=1).max()))
    return sorted(sig)[len(sig) // 2]

def main():
    T = targets_set(); A, B = range(0, 100), range(100, 200); out = {"rows": []}
    for sq, st in ((0, 0), (0.005, 0.005), (0.01, 0.01), (0.02, 0.02)):
        prior = noise_map(sq, st, A, T, 7) if st else None
        row = {"noise": f"{sq}/{st}", "rsos5_A": run(lambda: RSOS5(), sq, st, A, T, 7), "rsos5_B_shared": run(lambda: RSOS5(prior), sq, st, B, T, 7),
               "field_B": run(lambda: Field(False), sq, st, B, T, 7), "field_filtered_B": run(lambda: Field(True), sq, st, B, T, 7)}
        out["rows"].append(row)
        print(row["noise"], {k: (v["success"], v["median_steps_success"], v["reads_per_step_permille"], v["flops_per_step"], v["joint_path_rad_mean"], v["jitter_mean"]) for k, v in row.items() if k != "noise"}, flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"RESULT_{sys.argv[1] if len(sys.argv) > 1 else 'local'}.json"), "w"), indent=1)

if __name__ == "__main__": main()
