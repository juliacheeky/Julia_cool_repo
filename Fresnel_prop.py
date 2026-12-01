import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from scipy.ndimage import gaussian_filter1d
from PIL import Image
from scipy import interpolate
from xraydb import xray_delta_beta, material_mu, get_material
from scipy.ndimage import gaussian_filter
import scipy.optimize as opt
import xraydb as xdb

period_G1 = 7.045e-6        # Period of the G1 grating (meters) from Bertilson
grid_size = 2000        # Number of points in the x-axis
num_planes = 5001       # Number of z-planes to simulate
source_size = 0.5e-3  # Source size from Bertilson
#Lx = 3*2*np.sqrt(2*np.log(2))*source_size    # Total x-domain length three standard devs of the source Gaussian
Lx=period_G1 * 4
ps = Lx/grid_size # Pixel size in meters

h = 6.626e-34           # Planck's constant (J·s)
c = 3.0e8               # Speed of light (m/s)
q_e = 1.602176634e-19   # Electron charge [C]
r_e = 2.8179403227e-15  # Classical electron radius [m]
E_keV = 60              # Energy in keV
eV_to_J = 1.602e-19     # Conversion factor from eV to J (same as q_e)
twoD_pixel_size = (12*500)*1e-12 # 12*500 um^2 pixel size (from Sundberg paper)
flux_per_m2 = 4e12     # Flux per m^2 per second
#flux_lvels=np.linspace(1e9, flux_per_m2, 20)
flux_lvels = np.logspace(9, 12, 10)  # Flux levels in m^-2s^-1
# Convert energy to joules
E_J = E_keV * 1e3 * eV_to_J
wavelength = (h * c) / E_J  # Wavelength for 60 keV X-rays

z_max = 2 * period_G1**2 / wavelength  #  Talbot length
x = np.linspace(-Lx/2, Lx/2, grid_size)
z_values = np.linspace(0,z_max, num_planes)

num_iterations=10
# Source size (Gaussian width in meters)




detector_position_m = 1.2+z_max/4       
object_position_m   = 1.149
G1_position_m       = 1.2               # from Mechlem

scale = detector_position_m/G1_position_m
period_G0 = G1_position_m*period_G1/(detector_position_m-G1_position_m)


def abssqr(x):
    return np.real(x*np.conj(x))

def FT(x):
    return np.fft.fftshift(np.fft.fft(x)) # Fourier transform and shift

def iFT(x):
    return np.fft.ifft(np.fft.ifftshift(x)) # inverse Fourier transform and shift
    
def FresnelPropagator(E0, ps, lambda0, z):

    fx = np.fft.fftfreq(grid_size, ps) 
    fx = np.fft.fftshift(fx)
    H = np.exp(1j*(2 * np.pi / lambda0) * z) * np.exp(-1j * np.pi * lambda0 * z * (fx**2))

    E0fft = FT((E0))    # Fourier transform of input field
    G = H * E0fft       # Multiply spectrum with fresnel phase-factor
    Ef = iFT(G)         # Output after deshifting Fourier transform
    
    return Ef

def GaussianPSF(sigma, x):

    gaussian=(1/(sigma*np.sqrt(2*np.pi)))*np.exp(-x**2/(2*sigma**2))
    return gaussian

#G0 grating 
G0_absorb = np.where(np.mod(x, period_G0) < period_G0 / 2, 0, 1) 



#2.5 um PSF from Christel Sundberg

Data = np.array([[-9.000, 0.000],[-8.000, 0.000],[-6.968, 0.003],[-5.964, 0.009],[-4.987, 0.025],[-4.089, 0.060],
    [-3.256, 0.129],[-2.503, 0.229],[-1.856, 0.330],[-1.367, 0.447],[-0.997, 0.600],[-0.627, 0.780],
    [-0.390, 0.900],[0.000, 1.000],[0.007, 0.989],[0.443, 0.892],[0.641, 0.785],[0.918, 0.611],
    [1.394, 0.454],[1.830, 0.339],[2.424, 0.245],[3.124, 0.148],[3.877, 0.075],[4.987, 0.027],
    [6.004, 0.009],[7.008, 0.002],[8.000, 0.000],[9.000, 0.000]]).transpose()
xs = Data[0]*1e-6
cs = Data[1]
PSF = interpolate.interp1d(xs, cs, kind='linear', fill_value="extrapolate")



E0_absorb = np.where(np.mod(x, period_G1) < period_G1 / 2, 0, 1)  
E0_pi_phase = np.where(np.mod(x, period_G1) < period_G1 / 2, -1, 1)  
E0_pi2_phase = np.where(np.mod(x, period_G1) < period_G1 / 2, -1/2, 1)
binary_grating = np.exp(1j * np.pi * E0_pi2_phase ) # Convert to phase grating

intensity_map_absorb = np.zeros((grid_size, num_planes))
intensity_map_pi_phase = np.zeros((grid_size, num_planes))
intensity_map_pi2_phase = np.zeros((grid_size, num_planes))

detec_pos = len(z_values)//4


source_magnification = (detector_position_m - object_position_m)/object_position_m
G0_magnification = (detector_position_m - G1_position_m)/G1_position_m
object_magnification = detector_position_m/object_position_m

#G0_T = abs(G0.Transmission(self.x, setup.G0_magnification))**2
G0_T = 1
dx = 12e-6/16 # Bertilson Has a pixel size that is equal to the sampling step size of the high-resolution detector (set to 3.2 mu m) with 16 samples per pixel Julia: I pick the actual size of the pixel from Sundberg paper
#source_spatial_spectrum=GaussianPSF(source_size*2*np.sqrt(2*np.log(2)),x)

#G0_period_um = 2.58e-6 # Bertilson: The grating period was 2.58 mu m
#G0_magnification = (G2_position_m - self.G1_position_m)/self.G1_position_m

#self.x = np.linspace(-self.Nx/2, self.Nx/2, self.Nx)*dx



for i, z in enumerate(z_values):
    intensity_map_absorb[:, i] = abssqr(FresnelPropagator(E0_absorb, ps, wavelength, z))   # Compute intensity

for i, z in enumerate(z_values):
    intensity_map_pi_phase[:, i] = abssqr(FresnelPropagator(E0_pi_phase, ps, wavelength, z))   # Compute intensity

for i, z in enumerate(z_values):
    intensity_map_pi2_phase[:, i] = abssqr(FresnelPropagator(binary_grating, ps, wavelength, z))   # Compute intensity

def VisualizeIntensityMap(intensity_map, x, z_values):
    fig, axes = plt.subplots(1, 2, figsize=(20, 6), gridspec_kw={'width_ratios': [4, 1]})

    # First subplot: Talbot Carpet (wider)
    ax1 = axes[0]
    im = ax1.imshow(intensity_map, extent=[z_values.min(), z_values.max(), x.min(), x.max()], cmap='gray', aspect='auto')
    fig.colorbar(im, ax=ax1, label="Intensity")
    ax1.set_xlabel("z (meters)")
    ax1.set_ylabel("x (meters)")
    ax1.set_title("Talbot Carpet")

    z_line = z_max/4  # Example: middle of z range
    ax1.axvline(x=z_line, color='blue', linestyle='--', linewidth=2, label="z=Talbot/4")
    ax1.legend()

    # Second subplot: Intensity profiles at z=0 and Talbot distance (narrower)
    ax2 = axes[1]
    ax2.plot(x, intensity_map[:, len(z_values)//4], label='z=Talbot/4',color='blue')
    ax2.legend()
    ax2.set_xlabel("x (meters)")
    ax2.set_ylabel("Intensity")
    ax2.set_title("Intensity Profiles")

    plt.tight_layout()  # Adjust layout to avoid overlap
    plt.show()

def VisualizeIntensityMap3(intensity_map1, intensity_map2, x, z_values):
    fig, axes = plt.subplots(2, 2, figsize=(20, 12), gridspec_kw={'width_ratios': [4, 1]})

    # First subplot (Top-left): Talbot Carpet 1
    ax1 = axes[0, 0]
    im1 = ax1.imshow(intensity_map1, extent=[z_values.min(), z_values.max(), x.min(), x.max()], cmap='gray', aspect='auto')
    fig.colorbar(im1, ax=ax1, label="Intensity")
    ax1.set_xlabel("z (meters)")
    ax1.set_ylabel("x (meters)")
    ax1.set_title("Talbot Carpet (Absorb Grating)")

    # Vertical reference line in Talbot Carpet 1
    z_line = z_max  # Example: middle of z range
    ax1.axvline(x=z_line, color='red', linestyle='--', linewidth=2, label="Talbot Length")
    ax1.legend()

    # Second subplot (Top-right): Intensity profiles for Talbot Carpet 1
    ax2 = axes[0, 1]
    ax2.plot(x, intensity_map1[:, -1], label='z=Talbot', color='red')
    #ax2.plot(x, intensity_map1[:, 0], label='z=0')
    ax2.legend()
    ax2.set_xlabel("x (meters)")
    ax2.set_ylabel("Intensity")
    ax2.set_title("Intensity Profiles (Absorb Grating)")

    # Third subplot (Bottom-left): Talbot Carpet 2
    ax3 = axes[1, 0]
    im2 = ax3.imshow(intensity_map2, extent=[z_values.min(), z_values.max(), x.min(), x.max()], cmap='gray', aspect='auto')
    fig.colorbar(im2, ax=ax3, label="Intensity")
    ax3.set_xlabel("z (meters)")
    ax3.set_ylabel("x (meters)")
    ax3.set_title("Talbot Carpet (Phase Grating pi shift)")

    # Vertical reference line in Talbot Carpet 2
    ax3.axvline(x=z_max*(3/16), color='red', linestyle='--', linewidth=2, label="Talbot Length")
    ax3.legend()

    # Fourth subplot (Bottom-right): Intensity profiles for Talbot Carpet 2
    ax4 = axes[1, 1]
    ax4.plot(x, intensity_map2[:, int(len(z_values)//(16/3))], label='z=Talbot',color='red')
    #ax4.plot(x, intensity_map2[:, 0], label='z=0')
    ax4.legend()
    ax4.set_xlabel("x (meters)")
    ax4.set_ylabel("Intensity")
    ax4.set_title("Intensity Profiles (Phase Grating pi shift)")

    plt.tight_layout()  # Adjust layout to avoid overlap
    plt.show()

VisualizeIntensityMap3(intensity_map_absorb, intensity_map_pi_phase, x, z_values)
#VisualizeIntensityMap(intensity_map_pi2_phase, x, z_values)
#VisualizeIntensityMap(intensity_map_pre,x,z_values)

# Fresnel scaling theorem

intensity_map_pi2_phase_scaled = 1/scale**2*intensity_map_pi2_phase[:, int(detec_pos)]
#plt.plot(x*scale, intensity_map_pi2_phase_scaled)
#plt.show()

# convolution of the intensity map with detector point spread function
sigma1=(2.5e-6)/(np.sqrt(2*np.log(2))) #PSF of detector 
sigma2=(period_G0/4)/(np.sqrt(2*np.log(2))) # width of slits G0/4 for a duty cyle of 25% of G0
sigma= np.sqrt(sigma1**2+sigma2**2)

def ConvolveWithPSF(intensity_map, sigma, detec_pos,scale):
    # Convolve the intensity map with a Gaussian point spread function
    psf = GaussianPSF(sigma/scale, x)
    intensity_blurred = np.fft.ifft(np.fft.fft(intensity_map[:,detec_pos])*np.fft.fft(psf*ps))
    #intensity_blurred = np.convolve(intensity_map[:,-1], psf*ps, mode='same')
    return intensity_blurred

def plot_intensity(x, intensity_map, sigma,detec_pos,scale):
    #plt.plot(x, intensity_map[:, detec_pos]*flux_per_m2*twoD_pixel_size, label='Intensity without detector PSF')
    #plt.plot(x, ConvolveWithPSF(intensity_map*flux_per_m2*twoD_pixel_size, sigma,detec_pos=len(z_values)//8), label='Intensity with detector PSF')
    plt.plot(x, intensity_map[:, detec_pos], label='Intensity without detector PSF')
    plt.plot(x, ConvolveWithPSF(intensity_map_pi2_phase, sigma,detec_pos,scale), label='Intensity with detector PSF')
    plt.legend()
    plt.xlabel("x (meters)")
    plt.ylabel("Intensity")
    plt.show()

#plot_intensity(x, intensity_map_pi2_phase, sigma,detec_pos,scale)
#intensity_without_noise= 1/scale**2*ConvolveWithPSF(intensity_map_pi2_phase, sigma,detec_pos,scale)

def intensity_with_noise(x,intensity_map, sigma, flux, detec_pos):
    y_noisy_list = []
    for i in ConvolveWithPSF(intensity_map*flux*twoD_pixel_size, sigma, detec_pos, scale):
        y_noisy = np.random.poisson(i)
        y_noisy_list.append(y_noisy.real)

    return y_noisy_list

def plot_intensity_with_noise(x, intensity_map,flux):
    plt.plot(x, ConvolveWithPSF(intensity_map*flux*twoD_pixel_size, sigma, detec_pos, scale), label='Intensity with detector PSF')
    plt.scatter(x, intensity_with_noise(x, intensity_map, sigma, flux,detec_pos), color='red', s=4, label='signal with noise')
    plt.xlabel("x (meters)")
    plt.ylabel("Photons (amount)")
    plt.legend()
    plt.show()


#plot_intensity_with_noise(x, 1/scale**2*intensity_map_pi2_phase,flux=flux_lvels[2])
    #change the detec_pos depending on what grating is used!!

def negative_log_likelihood(params, x, y):
    a0, a1, phi = params
    y_model = a0+a1*np.cos(2*np.pi*x/period_G1+phi)  # Model function
    #y_noise = intensity_with_noise(x, intensity_map_absorb, sigma)
    L = np.sum(y_model-y*np.log(y_model))  # Poisson log-likelihood
    return L  # Minimizing error is equivalent to maximizing likelihood

def calculate_a0_a1_phi(x, num_iterations, flux, intensity_map, detec_pos):
    estimated_phi_values = []
    estimated_a0_values = []
    estimated_a1_values = []
    #initial_guess = [np.mean(intensity_without_noise*flux*twoD_pixel_size), 1.0, 0.0]
    initial_guess = [np.mean(intensity_with_noise(x, intensity_map, sigma, flux, detec_pos)), 40.0, 0.0]
    print(f" Initial guess a0: {initial_guess[0]:.3f}")
    for i in range(num_iterations):

        # Perform MLE using optimization
        result = opt.minimize(negative_log_likelihood, initial_guess, args=(x, intensity_with_noise(x, intensity_map, sigma, flux, detec_pos)))
        # Extract estimated parameters
        estimated_a0, estimated_a1, estimated_phi = result.x

        # Store the estimated_phi
        estimated_phi_values.append(estimated_phi)
        estimated_a0_values.append(estimated_a0)
        estimated_a1_values.append(estimated_a1)
        #print(f"Iteration {i+1}: Estimated a0 amplitude: {estimated_a0:.3f}")
        #print(f"Iteration {i+1}: Estimated a1 amplitude: {estimated_a1:.3f}")
        #print(f"Iteration {i+1}: Estimated phi: {estimated_phi:.3f}")

    variance_phi = np.var(estimated_phi_values, ddof=0)
    variance_a0 = np.var(estimated_a0_values, ddof=0)
    variance_a1 = np.var(estimated_a1_values, ddof=0)

    #print(f"Estimated mean a0: {np.mean(estimated_a0_values):.3f}")
    #print(f"Estimated mean a1: {np.mean(estimated_a1_values):.3f}")
    #print(f"Estimated mean Phase Shift: {np.mean(estimated_phi_values):.3f}")

    #print(f"Variance of estimated a0: {variance_a0:.3f}")
    #print(f"Variance of estimated a1: {variance_a1:.3f}")
    #print(f"Variance of estimated phi: {variance_phi:.6f}")  
    return estimated_phi_values, estimated_a0_values, estimated_a1_values


#calculate_a0_a1_phi(x,num_iterations, flux_per_m2, intensity_map_pi2_phase, detec_pos=len(z_values)//8)

#print(np.mean(estimated_phi_values1))
#print(np.mean(estimated_a0_values1))
#print(np.mean(estimated_a1_values1))


def plot_histograms(estimated_phi_values, estimated_a0_values, estimated_a1_values):
    # Create a 1x3 grid of subplots
    plt.figure(figsize=(15, 5))

    # Plot 1st histogram
    plt.subplot(1, 3, 1)  # 1 row, 3 columns, 1st subplot
    plt.hist(estimated_phi_values, bins=40, color='blue', alpha=0.7)
    plt.title('Distribution of Estimated Phase Shift')
    plt.xlabel('Estimated Phase Shift (phi)')
    plt.ylabel('Frequency')

    # Plot 2nd histogram
    plt.subplot(1, 3, 2)  # 1 row, 3 columns, 2nd subplot
    plt.hist(estimated_a0_values, bins=40, color='blue', alpha=0.7)
    plt.title('Distribution of Estimated a0')
    plt.xlabel('Estimated a0')
    plt.ylabel('Frequency')

    # Plot 3rd histogram
    plt.subplot(1, 3, 3)  # 1 row, 3 columns, 3rd subplot
    plt.hist(estimated_a1_values, bins=40, color='blue', alpha=0.7)
    plt.title('Distribution of Estimated a1')
    plt.xlabel('Estimated a1')
    plt.ylabel('Frequency')

    # Adjust spacing between plots
    plt.tight_layout()

    # Show the plots
    plt.show()

def plot_mean_estimated_values(x, estimated_phi_values, estimated_a0_values, estimated_a1_values,intensity_map, flux):
    mean_estimated_phi = np.mean(estimated_phi_values)
    mean_estimated_a0 = np.mean(estimated_a0_values)
    mean_estimated_a1 = np.mean(estimated_a1_values)
    plt.figure()
    plt.scatter(x, intensity_with_noise(x, intensity_map, sigma, flux, detec_pos=detec_pos), color='red', s=4, label='signal with example noise')
    plt.plot(x, mean_estimated_a0+mean_estimated_a1*np.cos(2*np.pi*x/(period_G1)+mean_estimated_phi), color='green', label='estimated cos(x)')
    plt.plot(x, ConvolveWithPSF(intensity_map*flux*twoD_pixel_size, sigma,detec_pos,scale), label='Intensity with detector PSF')
    plt.xlabel("x (meters)")
    plt.ylabel("Photons (amount)")
    plt.legend()
    plt.show()

#plot_histograms(estimated_phi_values1, estimated_a0_values1, estimated_a1_values1)
itits=10
#for i in range(itits):
    #estimated_phi_values1, estimated_a0_values1, estimated_a1_values1 = calculate_a0_a1_phi(x, num_iterations, flux_lvels[5], 1/scale**2*intensity_map_pi2_phase, detec_pos)
    #plot_mean_estimated_values(x, estimated_phi_values1, estimated_a0_values1, estimated_a1_values1, 1/scale**2*intensity_map_pi2_phase,flux=flux_lvels[5])

def plot_variance_vs_flux(flux_lvels, intensity_map, sigma):
    variance_phi_list = []
    for i in flux_lvels:
        #initial_guess = [np.mean(intensity_without_noise*i*twoD_pixel_size), 1.0, 0.0]
        initial_guess = [np.mean(intensity_with_noise(x, intensity_map, sigma, i, detec_pos)), 1.0, 0.0]
        estimated_phi_values, estimated_a0_values, estimated_a1_values = calculate_a0_a1_phi(x,num_iterations, i, intensity_map, detec_pos)
        variance_phi_list.append(np.var(estimated_phi_values, ddof=0))
        #plot_histograms(estimated_phi_values, estimated_a0_values, estimated_a1_values)
    plt.plot(flux_lvels, variance_phi_list, label='estimated phi from simulation')
    plt.yscale('log')
    plt.xscale('log')
    plt.xlabel("Flux (m⁻²s⁻¹)")
    plt.ylabel("Variance of estimated phi")
    plt.show()

#plot_variance_vs_flux(flux_lvels, 1/scale**2*intensity_map_pi2_phase, sigma)
material="H0.62536C0.27525N0.00276O0.09606Na0.00024S0.00017Cl0.00016" #adipose tissue from XrayDB
material ="H0.39234C0.15008N0.03487O0.31620Na0.00051Mg0.00096P0.03867S0.00109Ca0.06529" #bone from XrayDB

def Get_transmittance_and_phase(material, thickness_m, energy_keV): #gets abs value (transmittance) and Phase of a wave after passing through a medium
    wave_m = h*c/(energy_keV*1e3*q_e) # calculates Wavelength [m] form energy 
    formula, density = xdb.get_material(material) # get formel (like CH4) and density of material in XrayDB library
    delta, beta, att_cm = xdb.xray_delta_beta(formula, density, energy_keV*1e3) # gets real (delta) and imaginary part (beta) of refractive index of the material plus attenuation length in cm
    
    att_cm = 1/xdb.material_mu(material, energy_keV*1e3, kind='total') #they use some other formula to calculate the attenuation instead
    beta_total = wave_m/(4*np.pi*att_cm*1e-2) # calculation of the total attenuation attenuation coefficient
    
    E = np.exp(-1j*2*np.pi*thickness_m*(0 - delta - 1j*beta_total)/wave_m) # 0 - delta because phase is calculated relative vacuum Julia: E ist die Welle 
    Transmittance = np.abs(E)**2 # transmittance/ Intensität auf dem detector
    Phase = np.angle(E) #phase of the wave
    print(f"Formula: {formula}")
    print(f"Density: {density} g/cm³")
    print(f"Delta: {delta} cm²/g")
    print(f"Beta: {beta} cm²/g")
    return Transmittance, Phase

#Get_transmittance_and_phase(material, 0.1, E_keV)
formula, density = xdb.get_material(material)
delta, beta, att_cm = xdb.xray_delta_beta(formula, density, E_keV*1e3)
phi_cm = (2 * np.pi * delta / wavelength) / 1e2
mu_cm = (4 * np.pi * beta / wavelength) / 1e2


dx=0.1e-3/2
slice_thickness_m = 5e-3
photons_per_pixel=flux_lvels*twoD_pixel_size

slice_mass_kg = np.sum(density*1e3)*dx**2*slice_thickness_m
total_dose_Gy = E_J*photons_per_pixel/slice_mass_kg
#print(f"Total dose in Gy: {total_dose_Gy} Gy")


def compute_F(x, y_r, Q, phi_eff):
    F = np.zeros((3, 3))  
    for i in range(y_r.size):
        weight = 1 / y_r[i]  
        sin_phi = np.sin(phi_eff[i])
        cos_phi = np.cos(phi_eff[i])

        matrix_r = np.array([
            [y_r[i]**2, y_r[i] * Q * sin_phi, y_r[i] * Q * cos_phi],
            [y_r[i] * Q * sin_phi, Q**2 * sin_phi**2, Q**2 * sin_phi * cos_phi],
            [y_r[i] * Q * cos_phi, Q**2 * sin_phi * cos_phi, Q**2 * cos_phi**2]
        ])

        F += weight * matrix_r

    return F

total_thickness=10 #in cm

V=0.03
delta_phi=phi_cm*total_thickness


def plot_variance_vs_flux_CRLB(flux_lvels, intensity_map_pi2_phase):
    CRLB_list = []
    variance_phi_list = []
    for i in flux_lvels:
        b=np.mean(intensity_map_pi2_phase[:, detec_pos]*i*twoD_pixel_size)
        Q=b*np.exp(-mu_cm*total_thickness)*V
        phi_eff=2*np.pi*x/period_G1+delta_phi
        y_new=b*np.exp(-mu_cm*total_thickness)*(1+V*np.cos(2*np.pi*x/period_G1+delta_phi))
        F_matrix = compute_F(x, y_new, Q, phi_eff)
        F_matrix_inv = np.linalg.inv(F_matrix)
        CRLB_list.append(F_matrix_inv[1,1])
        #estimated_phi_values, estimated_a0_values, estimated_a1_values = calculate_a0_a1_phi(num_iterations, i, intensity_map_pi2_phase,len(z_values)//8)
        #variance_phi_list.append(np.var(estimated_phi_values, ddof=0))

    plt.plot(flux_lvels, CRLB_list, label='CRLB of phi variance')
    #plt.plot(flux_lvels, variance_phi_list, label='Variance of estimated phi')
    #plot_variance_vs_flux(flux_lvels, intensity_map_pi2_phase, sigma)
    plt.yscale('log')
    plt.xscale('log')
    plt.legend()
    plt.xlabel("Flux (m⁻²s⁻¹)")
    plt.ylabel("estimated phi")
    plt.show()




def plot_variance_vs_flux_CRLB(flux_lvels, intensity_map_pi2_phase):
    CRLB_phi_list = []
    for j in flux_lvels:
    
        phi, a0, a1 = calculate_a0_a1_phi(num_iterations,j, intensity_map_pi2_phase, detec_pos=len(z_values)//8)
        y_r = np.mean(a0)+np.mean(a1)*np.cos(2*np.pi*x/period_G1+np.mean(phi))
        Q = np.mean(a0)*np.mean(a1) 
        phi_eff = 2*np.pi*x/period_G1+np.mean(phi)
        F_matrix = compute_F(x, y_r, Q, phi_eff)
        F_matrix_inv = np.linalg.inv(F_matrix)
        print(F_matrix_inv[1,1])
        CRLB_phi_list.append(F_matrix_inv[1,1])

    plt.plot(flux_lvels, CRLB_phi_list)
    plt.yscale('log')
    plt.xscale('log')
    plt.xlabel("Flux (m⁻²s⁻¹)")
    plt.ylabel("CRLB of estimated phi")
    plt.show()

#phi, a0, a1 = calculate_a0_a1_phi(num_iterations, flux_per_m2, intensity_map_pi2_phase, detec_pos=len(z_values)//8)
#CRLB= np.mean(a0)/(x.size*np.mean(a1)**2)
#print(CRLB)
#print(np.var(phi, ddof=0))

def plot_variance_vs_flux_CRLB_analyt(flux_lvels, intensity_map_pi2_phase):
    variance_phi_list = []
    CRLB_list = []
    for i in flux_lvels:
        initial_guess = [np.mean(intensity_with_noise(x, intensity_map_pi2_phase, sigma, i, len(z_values)//8)), 1.0, 0.0]
        estimated_phi_values, estimated_a0_values, estimated_a1_values = calculate_a0_a1_phi(num_iterations, i, intensity_map_pi2_phase,len(z_values)//8)
        CRLB= np.mean(estimated_a0_values)/(x.size*np.mean(estimated_a1_values)**2)
        CRLB_list.append(CRLB)
        variance_phi_list.append(np.var(estimated_phi_values, ddof=0))

    plt.plot(flux_lvels, variance_phi_list, label='Variance of estimated phi')
    plt.plot(flux_lvels, CRLB_list, label='CRLB of estimated phi')
    plt.yscale('log')
    plt.xscale('log')
    plt.xlabel("Flux (m⁻²s⁻¹)")
    plt.ylabel("Variance of estimated phi")
    plt.legend()
    plt.show()
