import gurobipy as grb
import numpy as np
import os
from slice import Slice, URLLC, EMBB
from oran import Oran

def model(
        slices: list[Slice],
        oran_arch: Oran,
        H: int,
        t: int,
        state: dict,
        config: dict,
        reall: int = 1
) -> tuple[grb.Model, dict]:
    model = grb.Model("mpc-proxy")
    # model.setParam("MIPGap", 0.005)
    # model.setParam('TimeLimit', 1000)
    nECs = len(oran_arch.get_ecs())
    P_max = config["P_max"] if "P_max" in config else 1
    gamma = config["gamma"] if "gamma" in config else 0.7
    P_fix_net = config["P_fix_net"] if "P_fix_net" in config else 1
    ksi_erc = config["ksi_erc"] if "ksi_erc" in config else 1
    ksi_ee = config["ksi_ee"] if "ksi_ee" in config else 1
    
    X_keys = [(s.get_id(), h) for s in slices for h in (([-1] if s.get_one(t - 1) else []) + s.get_active_times(t))]
    X_type = [grb.GRB.BINARY if h == 0 or h == 1 else grb.GRB.CONTINUOUS for s in slices
               for h in (([-1] if s.get_one(t - 1) else []) + s.get_active_times(t))]
    x_keys = [(s.get_id(), f, e, h) for s in slices for f in s.get_F() for e in range(nECs) for h in (([-1] if s.get_one(t - 1) else [])
                                                                                                    + s.get_active_times(t))]
    x_type = [grb.GRB.BINARY if h == 0 or h == 1 else grb.GRB.CONTINUOUS for s in slices 
              for f in s.get_F() for e in range(nECs) for h in (([-1] if s.get_one(t - 1) else [])
                                                                                                    + s.get_active_times(t))]
    y_keys = [(s.get_id(), f, h) for s in slices for f in s.get_F() for h in (([-1] if s.get_one(t - 1) else [])
                                                                                                    + s.get_active_times(t))]
    y_type = [grb.GRB.BINARY if h == 0 or h == 1 else grb.GRB.CONTINUOUS for s in slices 
              for f in s.get_F() for h in (([-1] if s.get_one(t - 1) else []) + s.get_active_times(t))]                                                                                                  
    xy_keys = [(s.get_id(), f, e, h) for s in slices for f in sorted(s.get_F())[:-1] 
               for e in range(nECs) for h in (([-1] if s.get_one(t - 1) else []) + s.get_active_times(t))]                                            
    xy_type = [grb.GRB.BINARY if h == 0 or h == 1 else grb.GRB.CONTINUOUS for s in slices 
              for f in sorted(s.get_F())[:-1] for e in range(nECs) for h in (([-1] if s.get_one(t - 1) else [])
                                                                                                    + s.get_active_times(t))]
    C_keys = [(e, h) for e in range(nECs) for h in range(-1, H - t)]
    B_keys = [(e, h) for e in range(nECs) for h in range(-1, H - t)]
    u_keys = [(e, h) for e in range(nECs) for h in range(H - t)]
    u_type = [grb.GRB.BINARY if h == 0 else grb.GRB.CONTINUOUS for e in range(nECs) for h in range(H - t)]
    v_keys = [(e, h) for e in range(nECs) for h in range(H - t)]
    v_type = [grb.GRB.BINARY if h == 0 else grb.GRB.CONTINUOUS for e in range(nECs) for h in range(H - t)]
    if reall==1:
       xy_rec_keys = [(s.get_id(), f, e, h) for s in slices for f in s.get_F() for e in range(nECs) 
                    for h in s.get_reconfig_times(t)]
       xy_rec_type = [grb.GRB.BINARY if h == 0 else grb.GRB.CONTINUOUS for s in slices for f in s.get_F() for e in range(nECs) 
                    for h in s.get_reconfig_times(t)]
       yx_rec_keys = [(s.get_id(), f, e, h) for s in slices for f in s.get_F() for e in range(nECs) 
                    for h in s.get_reconfig_times(t)]
       yx_rec_type = [grb.GRB.BINARY if h == 0 else grb.GRB.CONTINUOUS for s in slices for f in s.get_F() for e in range(nECs) 
                    for h in s.get_reconfig_times(t)]
       x_rec_keys = [(s.get_id(), f, e, e_dot, h) for s in slices for f in s.get_F() for e in range(nECs) 
                    for e_dot in range(nECs) for h in s.get_reconfig_times(t) if e!=e_dot]
       x_rec_type = [grb.GRB.BINARY if h == 0 else grb.GRB.CONTINUOUS for s in slices for f in s.get_F() for e in range(nECs) 
                    for e_dot in range(nECs) for h in s.get_reconfig_times(t) if e!=e_dot]

    X = model.addVars(X_keys, vtype=X_type, lb = 0, ub = 1, name="X")
    x = model.addVars(x_keys, vtype=x_type, lb = 0, ub = 1, name="x")
    y = model.addVars(y_keys, vtype=y_type, lb = 0, ub = 1, name="y")
    xy = model.addVars(xy_keys, vtype=xy_type, lb = 0, ub = 1, name="xy")
    C = model.addVars(C_keys, vtype=grb.GRB.CONTINUOUS, lb=0, name="C")
    B = model.addVars(B_keys, vtype=grb.GRB.CONTINUOUS, lb=0, name="B")
    u = model.addVars(u_keys, vtype=u_type, lb = 0, ub = 1, name="u")
    v = model.addVars(v_keys, vtype=v_type, lb = 0, ub = 1, name="v")
    if reall==1:
        xy_rec = model.addVars(xy_rec_keys, vtype=xy_rec_type, lb = 0, ub = 1, name="xy_rec")
        yx_rec = model.addVars(yx_rec_keys, vtype=yx_rec_type, lb = 0, ub = 1, name="yx_rec")
        x_rec = model.addVars(x_rec_keys, vtype=x_rec_type, lb = 0, ub = 1, name="x_rec") 
    """
        Initial conditions:
            1. Admission Variables X_s(t_0)
            2. Placement variables x_s_f_e(t_0), y_s_f(t_0)
            3. Edge Cloud node capacity C_e(t_0)
            4. FH link bandwdith capacity B_e(t_0)
    """
    # 1
    X_init = state["X"]
    model.addConstrs(X[s.get_id(), -1] == X_init[s.get_id()] for s in list(filter(lambda s: s.get_one(t - 1), slices)))
    # 2.
    x_init = state["x"]
    model.addConstrs(x[s.get_id(), f, e, -1] == x_init[(s.get_id(), f, e)]
        for s in list(filter(lambda s: s.get_one(t - 1), slices)) for f in s.get_F() for e in range(nECs))
    y_init = state["y"]
    model.addConstrs(y[s.get_id(), f, -1] == y_init[(s.get_id(), f)]
        for s in list(filter(lambda s: s.get_one(t - 1), slices)) for f in s.get_F())
    # 3.
    C_init = state["C"]
    model.addConstrs(C[e, -1] == C_init[e] for e in range(nECs))
    # 4.
    B_init = state["B"]
    model.addConstrs(B[e, -1] == B_init[e] for e in range(nECs))
    """
        Constraints per time slot t + h across H:
            1. Computing capacity dynamics
            2. Bandwidth capacity dynamics
            3. Computing capacity on Edge and Regional Cloud
            4. Linearization of x_{s,f,e}(t) * y_{s,f+1}(t)
            5. Bandwidth capacity on Fronthaul and Midhaul links
            6. One replica per vnf for an active slice
            7. Function f1 (zero-indexed) should be strictly placed on an Edge Cloud  
            8. Adapt a service function chain execution model
            9. End-to-end delay constraint
            10. Fronthaul and Midhaul link utilization
            11. Admitted slice maintenance
            12. Linearization of x_{s,f,e}(t-Delta_tau) * y_{s,f}(t), y_{s,f}(t - Delta_tau) * x_{s,f,e}(t), x_{s,f,e}(t-Delta_tau) * x_{s,f,e_dot}(t)
            13. Power consumption per Edge Cloud, Fronthaul Link, Midhaul Link
            14. Reallocation cost
            15. revenue  
    """
    # 1. 
    model.addConstrs(C[e, h] == C[e, h - 1] + 
                    grb.quicksum(
                        ((x[s.get_id(), f, e, h] if s.get_one(t + h) else 0) - 
                         (x[s.get_id(), f, e, h - 1] if s.get_one(t+h-1) else 0)
                        ) * s.get_C()[f]
                    for s in slices for f in s.get_F())
                    for h in range(H - t) for e in range(nECs)) 
    # 2. 
    model.addConstrs(B[e, h] == B[e, h - 1] + 
                    grb.quicksum(
                        ((x[s.get_id(), 0, e, h] if s.get_one(t + h) else 0) - 
                         (x[s.get_id(), 0, e, h - 1] if s.get_one(t+h-1) else 0)
                        ) * s.get_B()[(-1, 0)]
                    for s in slices)
                    for h in range(H - t) for e in range(nECs)) 
    # 3.
    model.addConstrs(grb.quicksum(x[s.get_id(), f, e, h] * s.get_C()[f]
                       for s in list(filter(lambda s: s.get_one(t + h), slices)) for f in s.get_F()) 
                                        <= cap
                        for h in range(H - t) for e, cap in enumerate(oran_arch.get_ecs()))
    model.addConstrs(grb.quicksum(y[s.get_id(), f, h] * s.get_C()[f]
                       for s in list(filter(lambda s: s.get_one(t + h), slices)) for f in s.get_F()) 
                                        <= oran_arch.get_rc()
                        for h in range(H - t))
    # 4.
    model.addConstrs(xy[s.get_id(), f, e, h] >= x[s.get_id(), f, e, h] + y[s.get_id(), f + 1, h] - 1
                     for s in slices for h in s.get_active_times(t) for f in sorted(s.get_F())[:-1]
                     for e in range(nECs))
    # Modify linearization in case of continuous variables using McCormick envelopes
    # Probably you should use 2 addConstrs statements, one for time slots h=0, and one for the future time slots
    # 5.
    # model.addConstrs(grb.quicksum(x[s.get_id(), 0, e, h] * s.get_B()[(-1,0)]
    #                     for s in list(filter(lambda s: s.get_one(t + h), slices))) <= fh["bw"]
    #                  for h in range(H - t) for e, fh in enumerate(oran_arch.get_fhs()))
    # model.addConstrs(grb.quicksum(xy[s.get_id(), f, e, h] * s.get_B()[(f, f+1)]
    #                     for s in list(filter(lambda s: s.get_one(t + h), slices)) for f in sorted(s.get_F())[:-1]) <= mh["bw"]
    #                  for h in range(H - t) for e, mh in enumerate(oran_arch.get_mhs()))
    # 6.
    model.addConstrs(grb.quicksum(x[s.get_id(), f, e, h] for e in range(nECs)) + y[s.get_id(), f, h]
                     == X[s.get_id(), h]
                    for s in slices for h in s.get_active_times(t) for f in s.get_F())
    # 7.
    model.addConstrs(y[s.get_id(), 0, h] == 0
                     for s in slices for h in s.get_active_times(t))
    # 8.
    # Modify for future time slots using an M-approach
    model.addConstrs(x[s.get_id(), f, e, h] <= x[s.get_id(), f - 1, e, h] 
                     for s in slices for h in s.get_active_times(t) for f in (s.get_F() - {0})
                     for e in range(nECs))
    model.addConstrs(y[s.get_id(), f, h] <= y[s.get_id(), f + 1, h]
                     for s in slices for h in s.get_active_times(t) for f in sorted(s.get_F())[:-1])
    # 9.
    model.addConstrs(grb.quicksum(x[s.get_id(), 0, e, h] * fh["del"] + y[s.get_id(), sorted(s.get_F())[-1], h] * mh["del"]
                                  for e, (fh, mh) in enumerate(zip(oran_arch.get_fhs(), oran_arch.get_mhs()))) <= s.get_d_max()
                                  for s in slices for h in s.get_active_times(t))
    # 10.
    model.addConstrs(u[e, h] >= x[s.get_id(), 0, e, h]
                     for e in range(nECs) for h in range(H - t) for s in list(filter(lambda s: s.get_one(t + h), slices)))
    model.addConstrs(v[e, h] >= x[s.get_id(), 0, e, h] + y[s.get_id(), sorted(s.get_F())[-1], h]
                     for e in range(nECs) for h in range(H - t) for s in list(filter(lambda s: s.get_one(t + h), slices)))
    # 11.
    model.addConstrs(X[s.get_id(), h] >= X[s.get_id(), h - 1] for s in slices for h in s.get_reconfig_times(t))
    # 12.
    if reall == 1:
        # Modify linearization in case of continuous variables using McCormick envelopes
        # Probably you should use 2 addConstrs statements, one for time slots h=0, and one for the future time slots
        model.addConstrs(xy_rec[s.get_id(), f, e, h] >= x[s.get_id(), f, e, h - 1] + y[s.get_id(), f, h] - 1
                         for s in slices for h in s.get_reconfig_times(t) for f in s.get_F() for e in range(nECs))
        model.addConstrs(yx_rec[s.get_id(), f, e, h] >= x[s.get_id(), f, e, h] + y[s.get_id(), f, h - 1] - 1
                         for s in slices for h in s.get_reconfig_times(t) for f in s.get_F() for e in range(nECs))
        model.addConstrs(x_rec[s.get_id(), f, e, e_dot, h] >= x[s.get_id(), f, e, h  - 1] + x[s.get_id(), f, e_dot, h] - 1
                         for s in slices for h in s.get_reconfig_times(t) for f in s.get_F() for e in range(nECs) 
                         for e_dot in range(nECs) if e!=e_dot)
    else:
        # Need modification in case of continuous variables
        model.addConstrs(x[s.get_id(), f, e, h] >= x[s.get_id(), f, e, h - 1]
                         for s in slices for h in s.get_reconfig_times(t) for f in s.get_F() for e in range(nECs))
        model.addConstrs(y[s.get_id(), f, h] >= y[s.get_id(), f, h - 1]
                         for s in slices for h in s.get_reconfig_times(t) for f in s.get_F())
    # 13. 
    pc_ec = grb.quicksum(P_max * gamma * u[e ,h] + (1-gamma) * C[e, h] / cap * P_max for h in range(H - t) for e, cap in enumerate(oran_arch.get_ecs()))
    pc_fh = grb.quicksum(P_fix_net * u[e ,h] + B[e, h] / fh["bw"] for h in range(H - t) for e, fh in enumerate(oran_arch.get_fhs()))
    pc_mh = grb.quicksum(P_fix_net * v[e ,h] for h in range(H - t) for e, _ in enumerate(oran_arch.get_mhs()))
    # 14.
    reall_cost_er = ksi_erc * grb.quicksum(xy_rec[s.get_id(), f, e, h] + yx_rec[s.get_id(), f, e, h]
                                           for s in slices for h in s.get_reconfig_times(t) for f in s.get_F()
                                           for e in range(nECs)) if reall == 1 else 0
    reall_cost_ee = ksi_ee * grb.quicksum(x_rec[s.get_id(), f, e, e_dot, h] for s in slices for h in s.get_reconfig_times(t)
                                           for f in s.get_F() for e in range(nECs) for e_dot in range(nECs)
                                           if e!=e_dot) if reall == 1 else 0
    # 15.
    revenue = grb.quicksum([X[s.get_id(), h] * s.get_pr() for s in slices for h in s.get_active_times(t)]) 

    model.setObjective(revenue - pc_ec - pc_fh - pc_mh - reall_cost_er - reall_cost_ee, grb.GRB.MAXIMIZE)
    model.optimize()
    """
        Infeasible solution
    """
    if model.Status == grb.GRB.INFEASIBLE:
        model.computeIIS()
        model.write('iismodel.ilp')
        return model, {}
    """
        calculate solution
    """
    if t == 0:
        model.write(os.path.join(os.getcwd(),'m.mps'))
        model.write(os.path.join(os.getcwd(),'m.lp'))
        model.write(os.path.join(os.getcwd(),'m.sol'))

    # model.write(os.path.join(os.getcwd(),'m.sol'))
    X_sol = {(s.get_id(), h): int(round(X[s.get_id(), h].X)) for s in slices for h in s.get_active_times(t)}
    x_sol = {(s.get_id(), f, e, h): int(round(x[s.get_id(), f, e, h].X)) for s in slices for f in s.get_F() 
             for h in s.get_active_times(t) for e in range(nECs)}
    y_sol = {(s.get_id(), f, h): int(round(x[s.get_id(), f, e, h].X)) for s in slices for f in s.get_F() 
             for h in s.get_active_times(t) for e in range(nECs)}
    solution = {
        "X": X_sol,
        "x": x_sol,
        "y": y_sol,
    }
    return model, solution     