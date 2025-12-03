import numpy as np
import os
import pickle
import copy
import matplotlib.pyplot as plt
from oran import Oran
from slice import Slice, URLLC, EMBB
from model import model

class MPC(object):
    def __init__(self, 
                 seed: int, 
                 t0: int, 
                 H: int, 
                 oran_arch: Oran, 
                 test: int,
                 config: dict,
                 reall: int = 1
                 ):
        self._rng = np.random.default_rng(np.random.MT19937(seed=seed))
        self._t0 = t0
        self._H = H
        self._oran_arch = oran_arch
        self._test = test
        self._reall = reall 
        with open(os.path.join(os.getcwd(),f"datasets/test_{self._test}.pkl"), "rb") as f:
            self._slice_dataset = pickle.load(f)  
        for s in self._slice_dataset:
            s["accepted"] = np.zeros(self._H).astype(int)
        self._max_id = max([s["id"] for s in self._slice_dataset])
        self._state = {
          "X": {s["id"]: 0 for s in self._slice_dataset},
          "x": {(s["id"], f, e): 0 for s in self._slice_dataset for f in s["vnfs"] for e, _ in enumerate(self._oran_arch.get_ecs())},
          "y": {(s["id"], f): 0 for s in self._slice_dataset for f in s["vnfs"]},
          "C": np.zeros(len(self._oran_arch.get_ecs()), dtype=int),
          "B": np.zeros(len(self._oran_arch.get_ecs()), dtype=int)
        }  
        self._config = config
        self._mpc_results = []
        if self._reall == 1:
            self._one_shot_results = []  
    def one_shot(self, solution: dict) -> None:
        P_max = self._config["P_max"] if "P_max" in self._config else 1
        gamma = self._config["gamma"] if "gamma" in self._config else 0.7
        P_fix_net = self._config["P_fix_net"] if "P_fix_net" in self._config else 1
        ksi_erc = self._config["ksi_erc"] if "ksi_erc" in self._config else 1
        ksi_ee = self._config["ksi_ee"] if "ksi_ee" in self._config else 1
        # form slice dataset into a list form
        slices = []
        for s in self._slice_dataset:
            if s["type"] == "EMBB":
                slices.append(EMBB(s["id"], s["vnfs"], s["cpu"], s["bw"], s["ts"], s["hts"]))
            else:
                slices.append(URLLC(s["id"], s["vnfs"], s["cpu"], s["bw"], s["ts"], s["hts"]))
        C = np.zeros(len(self._oran_arch.get_ecs()), dtype=int)
        B = np.zeros(len(self._oran_arch.get_ecs()), dtype=int)
        for h in range(self._H):
            for e, _ in enumerate(self._oran_arch.get_ecs()):
                C[e] += sum([
                            ((solution["x"][(s.get_id(), f, e, h)] if (s.get_id(), h) in solution["X"] else 0) - 
                            (solution["x"][(s.get_id(), f, e , h - 1)] if (s.get_id(), h -1) in solution["X"] else 0)
                            ) * s.get_C()[f]
                    for s in slices for f in s.get_F()  
                ])
                B[e] += sum([
                    ((solution["x"][(s.get_id(), 0, e, h)] if (s.get_id(), h) in solution["X"] else 0) - 
                    (solution["x"][(s.get_id(), 0, e, h - 1)] if (s.get_id(), h - 1) in solution["X"] else 0)
                    ) * s.get_B()[(-1, 0)]
                    for s in slices
                ])
            u = np.array([1 if C[e] > 0 else 0 for e, _ in enumerate(self._oran_arch.get_ecs())])
            v = np.array([max([solution["x"][(s.get_id(), f, e, h)] * solution["y"][(s.get_id(), f, h)] for s in slices for 
                           f in sorted(s.get_F())[:-1] if (s.get_id(), h) in solution["X"]] + [0]) 
                           for e, _ in enumerate(self._oran_arch.get_ecs())])
            pc_ec = sum([P_max * gamma * u[e] + (1-gamma) * C[u] / cap * P_max for e, cap in enumerate(self._oran_arch.get_ecs())])
            pc_fh = sum([P_fix_net * u[e] + B[e]/ fh["bw"] for e, fh in enumerate(self._oran_arch.get_fhs())])
            pc_mh = sum([P_fix_net * v[e] for e, _ in enumerate(self._oran_arch.get_mhs())])
            reall_cost_er = ksi_erc * sum([solution["x"][(s.get_id(), f, e, h - 1)] * solution["y"][(s.get_id(), f, h)] +
                                        solution["x"][(s.get_id(), f, e, h)] * solution["y"][(s.get_id()),f, h - 1] 
                                        for s in slices for f in s.get_F() for e, _ in enumerate(self._oran_arch.get_ecs())
                                        if (s.get_id(), h) in solution["X"] and (s.get_id(), h -1) in solution["X"]])
            reall_cost_ee = ksi_ee * sum([solution["x"][(s.get_id(), f, e, h - 1)] * solution["x"][(s.get_id(), f, e_dot, h)]
                                        for s in slices for f in s.get_F() for e, _ in enumerate(self._oran_arch.get_ecs())
                                        for e_dot, _ in enumerate(self._oran_arch.get_ecs())
                                        if (s.get_id(), h) in solution["X"] and (s.get_id(), h - 1) in solution["X"] and e!=e_dot])
            rev = sum([solution["X"][(s.get_id(), h)] * s.get_pr() for s in slices if (s.get_id(), h) in solution["X"]])
            self._one_shot_results.append({
                "time": self._t0 + h,
                "active-slices": sum([1 for s in self._slice_dataset if (s["ts"] <= self._t0 + h) and (s["ts"] + s["hts"] -1 >= self._t0 + h)]),
                "accepted-slices": sum([solution["X"][(s.get_id(), h)] for s in slices if (s.get_id(), h) in solution["X"]]),
                'acc-slices': {s.get_id() for s in slices if (s.get_id(), h) in solution["X"] and solution["X"][s.get_id(),h]},
                "power-consumption": pc_ec + pc_fh + pc_mh,
                "reall-cost": reall_cost_er + reall_cost_ee,
                "rev": rev,
                "objective": rev - pc_ec - pc_fh - pc_mh - reall_cost_er -reall_cost_ee 
        })
    def update_forecasts(self, t: int) -> tuple[np.ndarray[int], np.ndarray[int]]:
        forecast_embb = [0 for _ in range(self._H - t)]
        forecast_urllc = [0 for _ in range(self._H - t)]
        for s in self._slice_dataset:
            if s["ts"] < t:
                continue
            if s["type"] == "EMBB":
                forecast_embb[s["ts"] - t] += 1
            else:
                forecast_urllc[s["ts"] - t] += 1
        for h in range(self._H - t + self._t0):
            if self._rng.random() >= -0.4 / (self._H - t) * h + 0.9:
                forecast_embb[h] = self._rng.choice(list(set(range(forecast_embb[h] + 2)).difference({forecast_embb[h]})))
            if self._rng.random() >= -0.4 / (self._H - t) * h + 0.9:
                forecast_urllc[h] = self._rng.choice(list(set(range(forecast_urllc[h] + 2)).difference({forecast_urllc[h]})))
        return forecast_embb, forecast_urllc
    def get_slice_requests(self, t: int, forecast_embb: np.ndarray[int], forecast_urllc: np.ndarray[int]):
        slices = []
        for s in self._slice_dataset:
            if s["ts"] < t:
                # already realized active slices
                if s["ts"] + s["hts"] - 1 >= t:
                    if s["type"] == "EMBB":
                        slices.append(EMBB(s["id"], s["vnfs"], s["cpu"], s["bw"], s["ts"], s["hts"]))
                    else:
                        slices.append(URLLC(s["id"], s["vnfs"], s["cpu"], s["bw"], s["ts"], s["hts"]))
            else:
                # get one by one the forecasts for the dataset
                # if not all slices from slice datasetet have been assigned to slice array
                # then there are slices that we didn't expect to come  
                if s["type"] == "EMBB":
                    if forecast_embb[s["ts"]- t] > 0:
                        slices.append(EMBB(s["id"], s["vnfs"], s["cpu"], s["bw"], s["ts"], s["hts"]))
                        forecast_embb[s["ts"]- t] -= 1
                else:
                    if forecast_urllc[s["ts"]- t] > 0:
                        slices.append(URLLC(s["id"], s["vnfs"], s["cpu"], s["bw"], s["ts"], s["hts"]))
                        forecast_urllc[s["ts"]- t] -= 1
        # Consider the case that we were expecting slice that finally didn't come
        max_id = self._max_id + 1
        for h in range(self._H-t):
            while forecast_embb[h] > 0:
                F = {f for f in range(5)}
                C = {f: self._rng.choice([2, 4, 8]) for f in range(5)}
                B = {(i, i+1) : 2 for i in range(-1, 4)}
                ht = int(np.clip(np.ceil(self._rng.exponential(scale=self._H/2)), 1, self._H - t - h))
                slices.append(EMBB(max_id, F, C, B, t + h, ht))
                max_id += 1
                forecast_embb[h] -= 1
            while forecast_urllc[h] > 0:
                F = {f for f in range(4)}
                C = {f: self._rng.choice([2, 4, 8]) for f in range(4)}
                B = {(i, i+1) : 1 for i in range(-1, 3)}
                ht = int(np.clip(np.ceil(self._rng.exponential(scale=self._H/2)), 1, self._H - t -h))
                slices.append(URLLC(max_id, F, C, B, t + h, ht))
                max_id += 1
                forecast_urllc[h] -= 1
        return slices

    def update_state(self, solution: dict, t: int) -> None:
        P_max = self._config["P_max"] if "P_max" in self._config else 1
        gamma = self._config["gamma"] if "gamma" in self._config else 0.7
        P_fix_net = self._config["P_fix_net"] if "P_fix_net" in self._config else 1
        ksi_erc = self._config["ksi_erc"] if "ksi_erc" in self._config else 1
        ksi_ee = self._config["ksi_ee"] if "ksi_ee" in self._config else 1
        # form slice dataset into a list form
        slices = []
        for s in self._slice_dataset:
            if s["type"] == "EMBB":
                slices.append(EMBB(s["id"], s["vnfs"], s["cpu"], s["bw"], s["ts"], s["hts"]))
            else:
                slices.append(URLLC(s["id"], s["vnfs"], s["cpu"], s["bw"], s["ts"], s["hts"]))
        # update cpu utilisation regarding edge nodes
        for e, _ in enumerate(self._oran_arch.get_ecs()):
            self._state["C"][e] +=  sum([
                        ((solution["x"][(s.get_id(), f, e, 0)] if (s.get_id(), 0) in solution["X"] else 0) - 
                          (self._state["x"][(s.get_id(), f, e)] if s.get_one(t - 1) else 0)
                        ) * s.get_C()[f]
                        for s in slices for f in s.get_F()
            ])
            self._state["B"][e] += sum([
                ((solution["x"][(s.get_id(), 0, e, 0)] if (s.get_id(), 0) in solution["X"] else 0) - 
                  (self._state["x"][(s.get_id(), 0, e)] if s.get_one(t - 1) else 0)
                ) * s.get_B()[(-1, 0)]
                for s in slices
            ])
        u = np.array([1 if self._state["C"][e] > 0 else 0 for e, _ in enumerate(self._oran_arch.get_ecs())])
        v = np.array([max([solution["x"][(s.get_id(), f, e, 0)] * solution["y"][(s.get_id(), f, 0)] for s in slices for 
                           f in sorted(s.get_F())[:-1] if (s.get_id(), 0) in solution["X"]] + [0]) 
                           for e, _ in enumerate(self._oran_arch.get_ecs())])
        pc_ec = sum([P_max * gamma * u[e] + (1-gamma) * self._state["C"][e] / cap * P_max for e, cap in
                      enumerate(self._oran_arch.get_ecs())]) 
        pc_fh = sum([P_fix_net * u[e] + self._state["B"][e]/ fh["bw"] for e, fh in enumerate(self._oran_arch.get_fhs())])
        pc_mh = sum([P_fix_net * v[e] for e, _ in enumerate(self._oran_arch.get_mhs())])
        reall_cost_er = ksi_erc * sum([self._state["x"][(s.get_id(), f, e)] * solution["y"][(s.get_id(), f, 0)] +
                                      solution["x"][(s.get_id(), f, e, 0)] * self._state["y"][(s.get_id()),f] 
                                      for s in slices for f in s.get_F() for e, _ in enumerate(self._oran_arch.get_ecs())
                                      if (s.get_id(), 0) in solution["X"]])
        reall_cost_ee = ksi_ee * sum([self._state["x"][(s.get_id(), f, e)] * solution["x"][(s.get_id(), f, e_dot, 0)]
                                      for s in slices for f in s.get_F() for e, _ in enumerate(self._oran_arch.get_ecs())
                                      for e_dot, _ in enumerate(self._oran_arch.get_ecs())
                                      if (s.get_id(), 0) in solution["X"] and e!=e_dot])
        rev = sum([solution["X"][(s.get_id(), 0)] * s.get_pr() for s in slices if (s.get_id(), 0) in solution["X"]])
        # update x variables regarding slices, vnfs, computing nodes
        for s in slices:
            if (s.get_id(), 0) in solution["X"]:
                for f in s.get_F():
                    for e,_ in enumerate(self._oran_arch.get_ecs()):
                        self._state["x"][(s.get_id(), f, e)] = solution["x"][(s.get_id(), f, e, 0)]
        # update X variables regarding slices
        for s in slices:
            if (s.get_id(), 0) in solution["X"]:
                self._state["X"][s.get_id()] = solution["X"][(s.get_id(), 0)]
                for ss in self._slice_dataset:
                    if ss["id"] == s.get_id():
                        ss["accepted"][t] = self._state["X"][s.get_id()]
        self._mpc_results.append({
            "time": t,
            "active-slices": sum([1 for s in self._slice_dataset if s["ts"] <= t and (s["ts"] + s["hts"] -1) >= t]),
            "accepted-slices": sum([self._state["X"][s.get_id()] for s in slices if (s.get_id(), 0) in solution["X"]]),
            'acc-slices': {s.get_id() for s in slices if (s.get_id(), 0) in solution["X"] and self._state["X"][s.get_id()]},
            "power-consumption": pc_ec + pc_fh + pc_mh,
            "reall-cost": reall_cost_er + reall_cost_ee,
            "rev": rev,
            "objective":  rev  - pc_ec - pc_fh - pc_mh - reall_cost_er - reall_cost_ee 
        })
        
        return
    
    def mpc(self) -> None:
        prediction_embb = []
        prediction_urllc = []
        for t in range(self._t0, self._H + self._t0):
            forecast_embb, forecast_urllc = self.update_forecasts(t)
            prediction_embb.append(forecast_embb[0])
            prediction_urllc.append(forecast_urllc[0])
            slices = self.get_slice_requests(t, forecast_embb, forecast_urllc)
            _, solution = model(slices, self._oran_arch, self._H, t, self._state, self._config, self._reall)
            if t==self._t0 and self._reall == 1: 
                self.one_shot(solution)
            self.update_state(solution, t)

        if self._reall == 1:
            with open(os.path.join(os.getcwd(), f"results/test_{self._test}/mpc.pkl"), "wb") as f:
                pickle.dump(self._mpc_results, f)
            with open(os.path.join(os.getcwd(), f"results/test_{self._test}/one_shot.pkl"), "wb") as f:
                pickle.dump(self._one_shot_results, f)
        else:
            with open(os.path.join(os.getcwd(), f"results/test_{self._test}/mpc_nr.pkl"), "wb") as f:
                pickle.dump(self._mpc_results, f)
        # print(self._slice_dataset)
        # print(self._mpc_results)
        # print(self._one_shot_results)
        real_embb = [0 for _ in range(self._H)]
        real_urllc = [0 for _ in range(self._H)]
        for s in self._slice_dataset:
            if s['type'] == "EMBB":
                real_embb[s['ts']] +=1
            else:
                real_urllc[s['ts']] += 1
        
        timesteps = np.arange(0, len(real_embb))
        plt.figure(figsize=(12, 5))
        plt.plot(timesteps, real_embb, label='Real', linewidth=2)
        plt.plot(timesteps, prediction_embb, label='Prediction', linestyle='--')

        plt.title("EMBB slice request arrivals per timestep (Real vs Prediction)")
        plt.xlabel("Timestep")
        plt.xticks(timesteps)
        plt.ylabel("Arrivals")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"results/test_{self._test}/forecast-embb.png")

        plt.figure(figsize=(12, 5))
        plt.plot(timesteps, real_urllc, label='Real', linewidth=2)
        plt.plot(timesteps, prediction_urllc, label='Prediction', linestyle='--')

        plt.title("URLLC slice request arrivals per timestep (Real vs Prediction)")
        plt.xlabel("Timestep")
        plt.xticks(timesteps)
        plt.ylabel("Arrivals")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"results/test_{self._test}/forecast-urllc.png") 