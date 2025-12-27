import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import sys
import cupy as cp
import time

"""
RECURSIVE INSTABILITY COLLAPSE (RIC) - SIMULATION ENGINE
--------------------------------------------------------
This script implements the N-Body integration logic described in the paper:
"Cosmological Implications of Recursive Instability Collapse" (Morgan, 2025).

USAGE:
Fill in the CONFIGURATION section below with values derived from the paper 
(e.g., Case A: Spiral/Rubin or Case B: Ring/Hoag).
"""

# --- CONFIG V3.2
N_PARTICLES =    
BATCH_SIZE =     
STEPS =             
FILENAME = "FILENAME.png"

A0_THRESHOLD =

print(f"Starte RIC-Simulation V3.2 [A100] (Stacked Header)...")

# --- SIMULATIONS KERN  ---
class GalaxySimulator:
    def __init__(self, n_particles, use_ric=False):
        self.n_particles = n_particles
        self.use_ric = use_ric
        self.G = 1.0
        self.a0 = A0_THRESHOLD
        self.positions = cp.zeros((n_particles, 2), dtype=cp.float32)
        self.velocities = cp.zeros((n_particles, 2), dtype=cp.float32) 
        self.masses = cp.zeros((n_particles, 1), dtype=cp.float32)
        self.acc = cp.zeros((n_particles, 2), dtype=cp.float32)
        self._initialize_galaxy()

    def _initialize_galaxy(self):
        self.positions[0] = cp.array([0.0, 0.0])
        self.masses[0] = 500000.0 
        self.velocities[0] = cp.array([0.0, 0.0])
        r = cp.random.exponential(scale=15.0, size=self.n_particles-1) + 5.0 
        theta = cp.random.uniform(0, 2*cp.pi, self.n_particles-1)
        self.positions[1:, 0] = r * cp.cos(theta)
        self.positions[1:, 1] = r * cp.sin(theta)
        self.masses[1:] = cp.random.uniform(0.5, 1.5, size=(self.n_particles-1, 1))
        v_circular = cp.sqrt(self.G * self.masses[0] / r)
        self.velocities[1:, 0] = -v_circular * cp.sin(theta)
        self.velocities[1:, 1] = v_circular * cp.cos(theta)
        self._compute_forces_batched()

    def _compute_forces_batched(self):
        pos = self.positions; n = self.n_particles; self.acc.fill(0.0)
        for i in range(0, n, BATCH_SIZE):
            end = min(i + BATCH_SIZE, n)
            pos_batch = pos[i:end] 
            delta_pos = pos_batch[:, None, :] - pos[None, :, :]
            dist_sq = cp.sum(delta_pos**2, axis=2) + 0.5 
            acc_mag_newton = self.G * self.masses.T / dist_sq
            if self.use_ric:
                acc_mag_final = cp.sqrt(acc_mag_newton**2 + acc_mag_newton * self.a0)
            else:
                acc_mag_final = acc_mag_newton
            acc_vec = acc_mag_final[..., None] * delta_pos / cp.sqrt(dist_sq)[..., None]
            self.acc[i:end] = cp.sum(acc_vec, axis=1)

    def step(self, dt=0.0002):
        self.velocities += self.acc * (0.5 * dt)
        self.positions += self.velocities * dt
        self._compute_forces_batched()
        self.velocities += self.acc * (0.5 * dt)

    def get_metrics(self):
        pos = cp.asnumpy(self.positions); vel = cp.asnumpy(self.velocities)
        r = np.sqrt(pos[:, 0]**2 + pos[:, 1]**2); v = np.sqrt(vel[:, 0]**2 + vel[:, 1]**2)
        r95 = np.percentile(r, 95); rogues = np.sum(r > 280)
        mask_outer = (r > 100) & (r < 250)
        v_outer_avg = np.mean(v[mask_outer]) if np.sum(mask_outer) > 0 else 0.0
        return {"r95": r95, "rogues": rogues, "v_outer": v_outer_avg, "max_v": np.max(v)}

    def get_analysis_data(self):
        return cp.asnumpy(self.positions), np.sqrt(cp.asnumpy(self.positions)[:,0]**2 + cp.asnumpy(self.positions)[:,1]**2), np.sqrt(cp.asnumpy(self.velocities)[:,0]**2 + cp.asnumpy(self.velocities)[:,1]**2)

    def get_rotation_curve(self, r, v):
        mask = (r > 5.0) & (r < 300.0) 
        r_bins = np.linspace(5.0, 300.0, 100) 
        v_means = []; r_means = []
        for i in range(len(r_bins)-1):
            bin_mask = mask & (r >= r_bins[i]) & (r < r_bins[i+1])
            if np.sum(bin_mask) > 10:
                v_means.append(np.mean(v[bin_mask])); r_means.append((r_bins[i] + r_bins[i+1])/2)
        return np.array(r_means), np.array(v_means)

# --- EXECUTION ---
if __name__ == "__main__":
    
    # 1. NEWTON RUN
    print("--- Phase 1: Newton ---")
    sim = GalaxySimulator(N_PARTICLES, use_ric=False)
    start_pos = cp.asnumpy(sim.positions).copy(); start_vel = cp.asnumpy(sim.velocities).copy(); start_mass = cp.asnumpy(sim.masses).copy()
    for i in tqdm(range(STEPS), desc="Simulating Newton", ncols=100): sim.step()
    pos_n, r_n, v_n = sim.get_analysis_data()
    metrics_n = sim.get_metrics()
    r_curve_n, v_curve_n = sim.get_rotation_curve(r_n, v_n)
    idx = slice(None, None, 5)
    pos_n_plot = pos_n[idx]; v_n_plot = v_n[idx]
    del sim; cp.get_default_memory_pool().free_all_blocks()

    # 2. RIC RUN
    print("\n--- Phase 2: RIC ---")
    sim = GalaxySimulator(N_PARTICLES, use_ric=True)
    sim.positions = cp.array(start_pos); sim.velocities = cp.array(start_vel); sim.masses = cp.array(start_mass); sim._compute_forces_batched()
    for i in tqdm(range(STEPS), desc="Simulating RIC   ", ncols=100): sim.step()
    pos_r, r_r, v_r = sim.get_analysis_data()
    metrics_r = sim.get_metrics()
    r_curve_r, v_curve_r = sim.get_rotation_curve(r_r, v_r)
    pos_r_plot = pos_r[idx]; v_r_plot = v_r[idx]

    # 3. PLOTTING - STACKED HEADER
    print("\nGeneriere Dashboard V3.2...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(24, 12), dpi=150)
    fig.patch.set_facecolor('black') 
    
    plt.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.05, wspace=0.05)

    # --- HEADER
    header_text = (
        f"SYSTEM PARAMETERS\n"
        f"-----------------\n"
        f"Particles : {N_PARTICLES}\n"
        f"Vacuum a0 : {A0_THRESHOLD}\n"
        f"Sim Steps : {STEPS}"\n
        f"Batch Size : {BATCH_SIZE}"
    )
    fig.text(0.5, 0.98, header_text, ha='center', va='top', fontsize=12, color='white', 
             fontfamily='monospace', fontweight='bold',
             bbox=dict(facecolor='#1a1a1a', edgecolor='white', boxstyle='round,pad=0.5', alpha=0.9))

    # --- PLOTS
    sc1 = ax1.scatter(pos_n_plot[:,0], pos_n_plot[:,1], s=0.15, c=v_n_plot, cmap='plasma', alpha=0.7)
    ax1.set_facecolor('black'); ax1.set_xlim(-300, 300); ax1.set_ylim(-300, 300)
    ax1.set_title(f'NEWTON STANDARD MODEL', fontsize=16, color='cyan', fontweight='bold', pad=15)
    ax1.axis('equal'); ax1.axis('off')
    
    stats_text_n = f"SIMULATION DATA [N]\n-------------------\nR95 Radius : {metrics_n['r95']:.1f}\nRogues     : {metrics_n['rogues']}\nAvg V_out  : {metrics_n['v_outer']:.1f}\nMax V      : {metrics_n['max_v']:.1f}"
    ax1.text(0.02, 0.98, stats_text_n, transform=ax1.transAxes, fontsize=10, color='cyan', fontfamily='monospace', va='top', bbox=dict(facecolor='black', alpha=0.6, edgecolor='cyan'))

    sc2 = ax2.scatter(pos_r_plot[:,0], pos_r_plot[:,1], s=0.15, c=v_r_plot, cmap='plasma', alpha=0.7)
    sc2.set_clim(sc1.get_clim())
    ax2.set_facecolor('black'); ax2.set_xlim(-300, 300); ax2.set_ylim(-300, 300)
    ax2.set_title(f'RIC FRAMEWORK', fontsize=16, color='red', fontweight='bold', pad=15)
    ax2.axis('equal'); ax2.axis('off')

    stats_text_r = f"SIMULATION DATA [RIC]\n---------------------\nR95 Radius : {metrics_r['r95']:.1f}\nRogues     : {metrics_r['rogues']}\nAvg V_out  : {metrics_r['v_outer']:.1f}\nMax V      : {metrics_r['max_v']:.1f}\n\nDELTA (RIC vs N)\nV-Boost    : +{metrics_r['v_outer'] - metrics_n['v_outer']:.1f}"
    ax2.text(0.98, 0.98, stats_text_r, transform=ax2.transAxes, fontsize=10, color='red', fontfamily='monospace', va='top', ha='right', bbox=dict(facecolor='black', alpha=0.6, edgecolor='red'))

    ax_ins = fig.add_axes([0.38, 0.1, 0.24, 0.2]) 
    ax_ins.set_facecolor('black')
    for spine in ax_ins.spines.values(): spine.set_edgecolor('white'); spine.set_alpha(0.5)
    ax_ins.plot(r_curve_n, v_curve_n, 'c--', label='Newton', alpha=0.7)
    ax_ins.plot(r_curve_r, v_curve_r, 'r-', label='RIC', linewidth=2.5)
    ax_ins.set_title("ROTATION VELOCITY", fontsize=10, color='white'); ax_ins.tick_params(colors='white', labelsize=8)
    ax_ins.legend(fontsize=8, facecolor='black', edgecolor='white', labelcolor='white'); ax_ins.grid(True, alpha=0.2, color='white')

    plt.savefig(FILENAME, facecolor='black', edgecolor='none')
    print(f"DONE! Dashboard saved to {FILENAME}")