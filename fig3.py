import numpy as np
import scipy.sparse as sparse
import scipy.sparse.linalg as linalg
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# ==========================================
# 1. Global Plot Style (Arial Font)
# ==========================================
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 16  # Slightly larger font for huge canvas
plt.rcParams['axes.linewidth'] = 2.0

# ==========================================
# 2. Physics Constants & Grid Setup
# ==========================================
HBAR = 0.6582
M_EFF = 0.001
V0 = 20.0

# --- ULTRA-HIGH RESOLUTION SIMULATION ---
L = 10.0
N = 1024  # Increased to 1024 for more physical detail. (Slower calculation)
print(f"Setting up simulation grid: N = {N}x{N} points.")
x = np.linspace(-L / 2, L / 2, N)
y = np.linspace(-L / 2, L / 2, N)
X, Y = np.meshgrid(x, y)
dx = x[1] - x[0]
R2 = X ** 2 + Y ** 2

# Momentum Grid
kx = np.fft.fftshift(np.fft.fftfreq(N, d=dx)) * 2 * np.pi
ky = np.fft.fftshift(np.fft.fftfreq(N, d=dx)) * 2 * np.pi
KX, KY = np.meshgrid(kx, ky)
KR = np.sqrt(KX ** 2 + KY ** 2)


# ==========================================
# 3. Core Physics Engine
# ==========================================
def solve_eigenstates(D_pump):
    V_mat = -V0 * np.exp(-8 * R2 / (D_pump ** 2))
    diag_V = sparse.diags(V_mat.reshape(N ** 2))

    ones = np.ones(N)
    D2 = sparse.diags([ones, -2 * ones, ones], [-1, 0, 1], shape=(N, N))
    I = sparse.eye(N)
    Laplacian = sparse.kron(D2, I) + sparse.kron(I, D2)
    prefactor = - (HBAR ** 2) / (2 * M_EFF * (dx ** 2))
    T_mat = prefactor * Laplacian

    H = T_mat + diag_V
    print("Solving eigenvalue problem (this may take a minute for N=1024)...")
    vals, vecs = linalg.eigsh(H, k=3, which='SA')
    idx = vals.argsort()
    psi1 = vecs[:, idx[1]].reshape(N, N)
    return psi1


def topological_filter_response(k_r, k_cutoff=1.0):
    return 1.0 - np.exp(-(k_r / k_cutoff) ** 4)


# ==========================================
# 4. Generate Data
# ==========================================
print(f"Starting Simulation...")
D_sim = 4.0
psi1 = solve_eigenstates(D_sim)

# Near Field
I_near = np.abs(psi1) ** 2
I_near = I_near / np.max(I_near)

# Far Field
print("Performing FFT and filtering...")
ft_psi = np.fft.fftshift(np.fft.fft2(psi1))
k_cut_val = 1.5
filter_mask = topological_filter_response(KR, k_cutoff=k_cut_val)
ft_psi_filtered = ft_psi * filter_mask
I_far = np.abs(ft_psi_filtered) ** 2
I_far = I_far / np.max(I_far)

# ==========================================
# 5. Visualization (Huge Canvas)
# ==========================================
# Increased fig size to (20, 10) inches
fig, axes = plt.subplots(1, 2, figsize=(22, 10))

# Positions for labels and titles
y_header = 1.02
x_label_offset = -0.08
x_title_center = 0.5

# --- Panel a: Near Field ---
ax1 = axes[0]
im1 = ax1.imshow(I_near, extent=[-L / 2, L / 2, -L / 2, L / 2], origin='lower',
                 cmap='magma', interpolation='bicubic')
ax1.set_xlabel('Position x ($\mu m$)', fontsize=18)
ax1.set_ylabel('Position y ($\mu m$)', fontsize=18)
ax1.tick_params(axis='both', which='major', labelsize=14)

ax1.text(x_label_offset, y_header, 'a', transform=ax1.transAxes,
         fontsize=32, fontweight='bold', va='bottom', ha='right')
ax1.text(x_title_center, y_header, 'Near-field Mode Profile ($M_1$)', transform=ax1.transAxes,
         fontsize=22, fontweight='bold', va='bottom', ha='center')

ax1.annotate('Central Node', xy=(0, 0), xytext=(-3, 3),
             arrowprops=dict(facecolor='white', shrink=0.05),
             color='white', fontsize=16, fontweight='bold')

# --- Panel b: Far Field ---
ax2 = axes[1]
k_lim = 4.0
im2 = ax2.imshow(I_far, extent=[kx.min(), kx.max(), ky.min(), ky.max()], origin='lower',
                 cmap='inferno', interpolation='bicubic')
ax2.set_xlim(-k_lim, k_lim)
ax2.set_ylim(-k_lim, k_lim)
ax2.set_xlabel('Momentum $k_x$ ($\mu m^{-1}$)', fontsize=18)
ax2.set_ylabel('Momentum $k_y$ ($\mu m^{-1}$)', fontsize=18)
ax2.tick_params(axis='both', which='major', labelsize=14)

ax2.text(x_label_offset, y_header, 'b', transform=ax2.transAxes,
         fontsize=32, fontweight='bold', va='bottom', ha='right')
ax2.text(x_title_center, y_header, 'Far-field Emission (Filtered)', transform=ax2.transAxes,
         fontsize=22, fontweight='bold', va='bottom', ha='center')

circle = plt.Circle((0, 0), k_cut_val, color='cyan', fill=False, linestyle='--', linewidth=2.0, alpha=0.8)
ax2.add_patch(circle)
ax2.text(k_cut_val + 0.2, 0, 'Filter Cutoff', color='cyan', fontsize=14, va='center')

# --- Colorbars ---
cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
cbar1.set_label('Norm. Intensity $|\psi|^2$', fontsize=16)
cbar1.ax.tick_params(labelsize=14)
cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
cbar2.set_label('Spectral Density $|\mathcal{F}\psi|^2$', fontsize=16)
cbar2.ax.tick_params(labelsize=14)

plt.tight_layout()

# Save Ultra-High Res
save_name = "fig3ab.png"
print(f"Saving ultra-high resolution image (20000x10000 pixels, DPI=1000)...")
# Increased DPI to 1000
plt.savefig(save_name, dpi=1000)
plt.show()

print(f"File generated: {save_name}. Check file size.")