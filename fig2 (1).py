import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.sparse import diags
from scipy.sparse.linalg import eigsh

# ==========================================
# 1. Physics Parameters
# ==========================================
hbar_c = 197.327
m_e = 0.511e6
m_eff_ratio = 7.8e-6
m_eff = m_eff_ratio * m_e
V0 = 11.0
D_pump = 4.0
w_pump = D_pump / 2.0
KE_coeff = (hbar_c**2) / (2 * m_eff)

# ==========================================
# 2. High Resolution Grid
# ==========================================
L = 12.0
N = 300
x = np.linspace(-L/2, L/2, N)
y = np.linspace(-L/2, L/2, N)
X, Y = np.meshgrid(x, y)
dx = x[1] - x[0]
N_sq = N * N

# ==========================================
# 3. Hamiltonian Construction
# ==========================================
R2 = X**2 + Y**2
V_pot = -V0 * np.exp(-2 * R2 / (w_pump**2))
V_vec = V_pot.reshape(-1)

diag_main = -4.0 * np.ones(N_sq)
off_1 = np.ones(N_sq - 1)
indices = np.arange(N_sq - 1)
wrap_mask = ((indices + 1) % N == 0)
off_1[wrap_mask] = 0
off_N = np.ones(N_sq - N)

offsets = [0, -1, 1, -N, N]
data = [diag_main, off_1, off_1, off_N, off_N]
Laplacian = diags(data, offsets, shape=(N_sq, N_sq), format='csc')
H = -KE_coeff * Laplacian / (dx**2) + diags([V_vec], [0], shape=(N_sq, N_sq))

# ==========================================
# 4. Solver
# ==========================================
print("Solving Schrödinger equation (High Res)...")
vals, vecs = eigsh(H, k=1, which='SA')
psi0 = vecs[:, 0].reshape(N, N)
psi0 = psi0 / np.sqrt(np.sum(np.abs(psi0)**2) * dx**2)

# ==========================================
# 5. Data Processing
# ==========================================
I_NF = np.abs(psi0)**2
I_NF /= np.max(I_NF)

psi_k = np.fft.fftshift(np.fft.fft2(psi0))
I_k = np.abs(psi_k)**2
I_k /= np.max(I_k)

dk = 2 * np.pi / L
k_axis = np.fft.fftshift(np.fft.fftfreq(N, d=dx)) * 2 * np.pi
KX, KY = np.meshgrid(k_axis, k_axis)

K_sq = KX**2 + KY**2
eta = K_sq / np.max(K_sq)

I_FF = I_k * eta
I_FF /= np.max(I_FF) if np.max(I_FF) > 1e-10 else 1.0

# ==========================================
# 6. Compact Plotting
# ==========================================
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['mathtext.fontset'] = 'custom'
plt.rcParams['mathtext.rm'] = 'Arial'
plt.rcParams['mathtext.it'] = 'Arial:italic'
plt.rcParams['mathtext.bf'] = 'Arial:bold'

# Slightly reduced figure height to remove vertical whitespace
fig = plt.figure(figsize=(10, 8.5)) 

# Tighter spacing: wspace/hspace reduced from 0.3 to 0.25
gs = gridspec.GridSpec(2, 2, wspace=0.25, hspace=0.25)

cmap_field = 'inferno'
extent_r = [-L/2, L/2, -L/2, L/2]
extent_k = [k_axis[0], k_axis[-1], k_axis[0], k_axis[-1]]
zoom_k = 4.0 

plot_data = [
    (I_NF, extent_r, 'a', r'Near-field Density $|\psi(\mathbf{r})|^2$', r'Position $x$ ($\mu m$)', False),
    (I_k,  extent_k, 'b', r'Momentum Dist. $|\widetilde{\psi}(\mathbf{k})|^2$', r'Momentum $k_x$ ($\mu m^{-1}$)', True),
    (eta,  extent_k, 'c', r'BIC Filter $\eta(\mathbf{k}) \propto k^2$', r'Momentum $k_x$ ($\mu m^{-1}$)', True),
    (I_FF, extent_k, 'd', r'Far-field Emission $I_{FF}$', r'Momentum $k_x$ ($\mu m^{-1}$)', True)
]

for i, (data, ext, label, title, xlabel, is_kspace) in enumerate(plot_data):
    ax = fig.add_subplot(gs[i])
    
    im = ax.imshow(data, extent=ext, origin='lower', cmap=cmap_field, interpolation='bicubic')
    
    # Labels moved slightly closer
    ax.text(-0.08, 1.02, label, transform=ax.transAxes, fontsize=16, fontweight='bold', va='bottom')
    
    # Title with less padding
    ax.set_title(title, fontsize=12, pad=6)
    
    ax.set_xlabel(xlabel, fontsize=10)
    
    if i == 0: 
        ax.set_ylabel(r'Position $y$ ($\mu m$)', fontsize=10)
    else: 
        ax.set_ylabel(r'Momentum $k_y$ ($\mu m^{-1}$)', fontsize=10)
        
    if is_kspace:
        ax.set_xlim(-zoom_k, zoom_k)
        ax.set_ylim(-zoom_k, zoom_k)
        ax.axhline(0, color='white', linestyle=':', linewidth=0.5, alpha=0.5)
        ax.axvline(0, color='white', linestyle=':', linewidth=0.5, alpha=0.5)
    else:
        ax.set_xlim(-4, 4)
        ax.set_ylim(-4, 4)

    ax.set_xticks([])
    ax.set_yticks([])

# Caption closer to bottom plots
fig.text(0.5, 0.01, '"The dark center is a topological signature, not a density void."', 
         ha='center', fontsize=12, style='italic')

# Tight layout with specific rectangle to crop edges
# rect=[left, bottom, right, top]
plt.tight_layout(rect=[0, 0.03, 1, 1])

output_filename = 'fig2_invisible_ground_state.png'
plt.savefig(output_filename, dpi=600, bbox_inches='tight')
print(f"Compact high-res figure saved to {output_filename}")