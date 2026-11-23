#!/usr/bin/env python3
"""
Apply Thermal Spike Velocity Distribution using TREKIS Data

This script reads an Extended XYZ file (GPUMD format), applies velocity distribution
based on TREKIS energy deposition data (Radial_Track_energy[eV_A^-3].txt), and writes
the output structure with new velocities.

TREKIS data format:
  - First column: Radius [Å]
  - Remaining columns: Energy density [eV/Å³] at different times (0.01fs, 0.10fs, 1.00fs, 10.00fs, 100.00fs)
  - This script uses the 100fs column (last column) as the energy source

Unit conversion:
  - TREKIS gives energy density ε(r) [eV/Å³]
  - Convert to per-atom energy: E_atom = ε(r) / n_atom [eV]
  - where n_atom is the atomic number density [atoms/Å³]

Note: This script assumes GPUMD unit conventions:
- Input velocities: Å/fs (converted internally to Å/ps for calculations)
- Output velocities: Å/fs (GPUMD compatible)
- Internal calculations use Å/ps for consistency with typical MD units

Usage:
    uv run python apply_thermal_spike_trekis.py input.xyz trekis_data.txt output_dir/ --axis z
    uv run python apply_thermal_spike_trekis.py input.xyz trekis_data.txt output_dir/ --axis z --time 100.00
    uv run python apply_thermal_spike_trekis.py input.xyz trekis_data.txt output_dir/ --axis z -k 0.5
"""

import argparse
import json
import numpy as np
import sys
from pathlib import Path
from scipy.interpolate import interp1d
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

# Import MDemon
try:
    import MDemon as md
except ImportError:
    print("Error: MDemon library not found. Please install it first.")
    print("Installation: uv pip install MDemon")
    sys.exit(1)


def parse_trekis_file(trekis_file, time_column='100.00'):
    """
    Parse TREKIS Radial_Track_energy[eV_A^-3].txt file.
    
    Parameters
    ----------
    trekis_file : str or Path
        Path to TREKIS energy deposition file
    time_column : str
        Time point to use (e.g., '100.00' for 100.00fs column)
    
    Returns
    -------
    radius_angstrom : np.ndarray
        Radial distances in Å
    energy_density : np.ndarray
        Energy density in eV/Å³
    """
    radius_list = []
    energy_list = []
    column_idx = None
    
    with open(trekis_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            # Parse header line to find column index
            if line.startswith('#'):
                parts = line.split()
                # Find column with matching time
                for i, part in enumerate(parts):
                    if time_column in part:
                        column_idx = i
                        print(f"   Found time column '{part}' at index {i}")
                        break
                if column_idx is None:
                    # Default to last column (100.00fs)
                    column_idx = len(parts) - 1
                    print(f"   Time column '{time_column}' not found, using last column (index {column_idx})")
                continue
            
            # Parse data lines
            parts = line.split()
            if len(parts) >= column_idx + 1:
                try:
                    radius = float(parts[0])
                    energy = float(parts[column_idx])
                    radius_list.append(radius)
                    energy_list.append(energy)
                except ValueError:
                    continue
    
    return np.array(radius_list), np.array(energy_list)


def calculate_atom_density(coordinates, box):
    """
    Calculate atomic number density from structure.
    
    Parameters
    ----------
    coordinates : np.ndarray
        Atomic coordinates
    box : np.ndarray
        Box dimensions
    
    Returns
    -------
    float
        Atomic number density in atoms/Å³
    """
    n_atoms = len(coordinates)
    
    # Calculate box volume
    if len(box.shape) == 1:
        # Orthogonal box: [lx, ly, lz, ...]
        volume = box[0] * box[1] * box[2]
    else:
        # Triclinic box: calculate from vectors
        volume = np.abs(np.dot(box[0], np.cross(box[1], box[2])))
    
    return n_atoms / volume


def apply_thermal_spike_trekis(input_file, trekis_file, output_dir, axis='z', 
                                initial_temp=300.0, time_column='100.00',
                                atom_density=None, energy_scale=1.0):
    """
    Apply thermal spike velocity distribution using TREKIS data.
    
    Parameters
    ----------
    input_file : str or Path
        Path to input XYZ file
    trekis_file : str or Path
        Path to TREKIS energy deposition file (Radial_Track_energy[eV_A^-3].txt)
    output_dir : str or Path
        Path to output directory (files will be auto-named)
    axis : str
        Central axis for radial distribution ('x', 'y', or 'z')
    initial_temp : float
        Initial temperature in Kelvin (for thermal velocity)
    time_column : str
        Time point to use from TREKIS data (default: '100.00' for 100fs)
    atom_density : float or None
        Atomic number density in atoms/Å³. If None, calculate from structure.
    energy_scale : float
        Energy scaling factor (default: 1.0). Energy deposition is multiplied by this factor.
    
    Returns
    -------
    None
    """
    print(f"=" * 60)
    print(f"Applying Thermal Spike using TREKIS Data")
    print(f"=" * 60)
    
    # Validate axis
    axis = axis.lower()
    if axis not in ['x', 'y', 'z']:
        raise ValueError(f"Invalid axis '{axis}'. Must be 'x', 'y', or 'z'.")
    
    axis_idx = {'x': 0, 'y': 1, 'z': 2}[axis]
    axis_name = {'x': 'X-axis', 'y': 'Y-axis', 'z': 'Z-axis'}[axis]
    
    # Create output directory if it doesn't exist
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)
    
    # Generate output file names
    input_basename = Path(input_file).stem
    trekis_parent = Path(trekis_file).parent.name  # e.g., "Ta_E_30.00_MeV_100.00_fs"
    
    # Extract ion info from TREKIS folder name
    ion_info = trekis_parent.replace('_E_', '_').replace('_fs', 'fs')
    
    # Generate base output filename
    output_basename = f"{input_basename}_{ion_info}_{axis}axis_trekis"
    
    # Define output file paths
    output_file = output_dir_path / f"{output_basename}.xyz"
    plot_output = output_dir_path / f"{output_basename}_temperature_radial.png"
    json_output = output_dir_path / f"{output_basename}_temperature_data.json"
    
    print(f"\nOutput files will be generated:")
    print(f"   Structure: {output_file.name}")
    print(f"   Plot:      {plot_output.name}")
    print(f"   Data:      {json_output.name}")
    
    # Read TREKIS data first to display info
    print(f"\n1. Reading TREKIS Energy Deposition Data")
    print(f"   TREKIS file: {trekis_file}")
    print(f"   Time point: {time_column} fs")
    
    radius_angstrom, energy_density = parse_trekis_file(trekis_file, time_column)
    
    print(f"   Number of radial points: {len(radius_angstrom)}")
    print(f"   Radial range: {radius_angstrom.min():.1f} - {radius_angstrom.max():.1f} Å")
    print(f"   Energy density range: {energy_density.min():.6e} - {energy_density.max():.6e} eV/Å³")
    
    # Read structure
    print(f"\n2. Reading Structure")
    print(f"   Input file: {input_file}")
    
    u = md.Universe(str(input_file))
    atoms = u.atoms
    n_atoms = len(atoms)
    
    print(f"   Number of atoms: {n_atoms}")
    print(f"   Box dimensions: {u.box}")
    
    # Get atomic data
    coordinates = atoms.coordinate  # Å
    masses = np.array([a.mass for a in atoms])  # g/mol
    
    # Calculate atomic number density
    if atom_density is None:
        atom_density = calculate_atom_density(coordinates, u.box)
        print(f"   Calculated atomic number density: {atom_density:.6f} atoms/Å³")
    else:
        print(f"   Using specified atomic number density: {atom_density:.6f} atoms/Å³")
    
    # Get or initialize velocities
    try:
        velocities = atoms.velocity  # Read velocities from file
        # Note: GPUMD outputs velocities in Å/fs, need to convert to Å/ps
        velocities = velocities * 1000.0  # Convert from Å/fs to Å/ps
        has_initial_velocity = True
    except:
        # If no velocities, initialize from Maxwell-Boltzmann distribution
        velocities = initialize_velocities(masses, initial_temp)
        has_initial_velocity = False
    
    print(f"   Initial velocities: {'Present (converted from Å/fs to Å/ps)' if has_initial_velocity else f'Generated (T={initial_temp}K)'}")
    
    # Calculate box center
    if len(u.box.shape) == 1 and len(u.box) >= 6:
        center = (u.box[6::2] + u.box[7::2]) / 2 if len(u.box) >= 8 else np.array([0, 0, 0])
    else:
        center = np.array([u.box[0, 0]/2, u.box[1, 1]/2, u.box[2, 2]/2])
    
    print(f"   Box center: [{center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}] Å")
    print(f"   Central axis: {axis_name}")
    
    # Get box dimensions and boundaries
    if len(u.box.shape) == 1 and len(u.box) >= 6:
        box_lx, box_ly, box_lz = u.box[0], u.box[1], u.box[2]
        if len(u.box) >= 12:
            x_lo, x_hi = u.box[6], u.box[7]
            y_lo, y_hi = u.box[8], u.box[9]
            z_lo, z_hi = u.box[10], u.box[11]
        else:
            x_lo, x_hi = 0, box_lx
            y_lo, y_hi = 0, box_ly
            z_lo, z_hi = 0, box_lz
    else:
        box_lx = u.box[0, 0]
        box_ly = u.box[1, 1]
        box_lz = u.box[2, 2]
        x_lo, x_hi = 0, box_lx
        y_lo, y_hi = 0, box_ly
        z_lo, z_hi = 0, box_lz
    
    # Calculate radial distances from the central axis
    print(f"\n3. Calculating Radial Distances")
    
    if axis_idx == 0:  # X-axis
        radial_distances = np.sqrt(
            (coordinates[:, 1] - center[1])**2 + 
            (coordinates[:, 2] - center[2])**2
        )
        dist_to_y_edge = np.minimum(np.abs(coordinates[:, 1] - y_hi), np.abs(coordinates[:, 1] - y_lo))
        dist_to_z_edge = np.minimum(np.abs(coordinates[:, 2] - z_hi), np.abs(coordinates[:, 2] - z_lo))
        dist_to_boundary = np.minimum(dist_to_y_edge, dist_to_z_edge)
        cross_section_half_size = min(box_ly, box_lz) / 2.0
    elif axis_idx == 1:  # Y-axis
        radial_distances = np.sqrt(
            (coordinates[:, 0] - center[0])**2 + 
            (coordinates[:, 2] - center[2])**2
        )
        dist_to_x_edge = np.minimum(np.abs(coordinates[:, 0] - x_hi), np.abs(coordinates[:, 0] - x_lo))
        dist_to_z_edge = np.minimum(np.abs(coordinates[:, 2] - z_hi), np.abs(coordinates[:, 2] - z_lo))
        dist_to_boundary = np.minimum(dist_to_x_edge, dist_to_z_edge)
        cross_section_half_size = min(box_lx, box_lz) / 2.0
    else:  # Z-axis
        radial_distances = np.sqrt(
            (coordinates[:, 0] - center[0])**2 + 
            (coordinates[:, 1] - center[1])**2
        )
        dist_to_x_edge = np.minimum(np.abs(coordinates[:, 0] - x_hi), np.abs(coordinates[:, 0] - x_lo))
        dist_to_y_edge = np.minimum(np.abs(coordinates[:, 1] - y_hi), np.abs(coordinates[:, 1] - y_lo))
        dist_to_boundary = np.minimum(dist_to_x_edge, dist_to_y_edge)
        cross_section_half_size = min(box_lx, box_ly) / 2.0
    
    print(f"   Radial distance range: {radial_distances.min():.3f} - {radial_distances.max():.3f} Å")
    print(f"   Distance to boundary range: {dist_to_boundary.min():.3f} - {dist_to_boundary.max():.3f} Å")
    
    # Interpolate energy density
    print(f"\n4. Interpolating Energy Density and Converting to Per-Atom Energy")
    
    # Create interpolation function for energy density
    # Use linear interpolation, with zero outside the data range
    interp_func = interp1d(radius_angstrom, energy_density, kind='linear', 
                          bounds_error=False, 
                          fill_value=(energy_density[0], 0.0))  # Zero at large radii
    
    # Get energy density at each atom's position
    energy_density_at_atoms = interp_func(radial_distances)
    energy_density_at_atoms = np.nan_to_num(energy_density_at_atoms, nan=0.0)
    energy_density_at_atoms = np.maximum(energy_density_at_atoms, 0.0)  # Ensure non-negative
    
    # Convert energy density [eV/Å³] to per-atom energy [eV]
    # E_atom = ε(r) / n_atom * k (where k is the energy scaling factor)
    energy_per_atom = (energy_density_at_atoms / atom_density) * energy_scale
    
    print(f"   Energy density at atoms range: {energy_density_at_atoms.min():.6e} - {energy_density_at_atoms.max():.6e} eV/Å³")
    print(f"   Energy scaling factor: {energy_scale:.4f}")
    print(f"   Per-atom energy range: {energy_per_atom.min():.4f} - {energy_per_atom.max():.4f} eV")
    print(f"   Total deposited energy: {energy_per_atom.sum():.2f} eV")
    
    # Calculate kinetic energies
    print(f"\n5. Calculating New Velocities")
    
    # Initial kinetic energies
    initial_kinetic_energies = 0.5 * masses * np.sum(velocities**2, axis=1)
    
    # Convert deposited energy (eV) to kinetic energy units (g/mol * Å²/ps²)
    # 1 eV ≈ 9.6485e3 g/mol⋅Å²/ps²
    eV_to_kinetic_units = 9.6485e3
    deposited_energy_kinetic_units = energy_per_atom * eV_to_kinetic_units
    
    # Total kinetic energies
    total_kinetic_energies = initial_kinetic_energies + deposited_energy_kinetic_units
    
    print(f"   Initial KE range: {initial_kinetic_energies.min():.2e} - {initial_kinetic_energies.max():.2e} g/mol⋅Å²/ps²")
    print(f"   Deposited E range: {deposited_energy_kinetic_units.min():.2e} - {deposited_energy_kinetic_units.max():.2e} g/mol⋅Å²/ps²")
    print(f"   Total KE range: {total_kinetic_energies.min():.2e} - {total_kinetic_energies.max():.2e} g/mol⋅Å²/ps²")
    
    # Calculate new velocities
    new_velocity_magnitudes = np.sqrt(2 * total_kinetic_energies / masses)
    old_velocity_magnitudes = np.sqrt(np.sum(velocities**2, axis=1))
    
    # Calculate scaling factors
    velocity_scale_factors = np.divide(
        new_velocity_magnitudes, 
        old_velocity_magnitudes,
        out=np.zeros_like(new_velocity_magnitudes),
        where=old_velocity_magnitudes != 0
    )
    
    # Handle zero velocity atoms
    zero_velocity_mask = old_velocity_magnitudes == 0
    n_zero_velocity = np.sum(zero_velocity_mask)
    
    print(f"   Atoms with zero velocity: {n_zero_velocity}")
    print(f"   Old velocity magnitude range: {old_velocity_magnitudes.min():.2e} - {old_velocity_magnitudes.max():.2e} Å/ps")
    print(f"   New velocity magnitude range: {new_velocity_magnitudes.min():.2e} - {new_velocity_magnitudes.max():.2e} Å/ps")
    
    if n_zero_velocity < n_atoms:
        print(f"   Velocity scale factor range: {velocity_scale_factors[~zero_velocity_mask].min():.2e} - {velocity_scale_factors[~zero_velocity_mask].max():.2e}")
    
    # Calculate new velocities
    new_velocities = velocities.copy()
    
    # Scale existing velocities
    new_velocities[~zero_velocity_mask] = (
        velocities[~zero_velocity_mask] * 
        velocity_scale_factors[~zero_velocity_mask, np.newaxis]
    )
    
    # Assign random directions for zero-velocity atoms
    if n_zero_velocity > 0:
        np.random.seed(42)  # For reproducibility
        random_directions = np.random.randn(n_zero_velocity, 3)
        random_directions /= np.linalg.norm(random_directions, axis=1)[:, np.newaxis]
        new_velocities[zero_velocity_mask] = (
            random_directions * 
            new_velocity_magnitudes[zero_velocity_mask, np.newaxis]
        )
    
    # Verify kinetic energies
    calculated_new_ke = 0.5 * masses * np.sum(new_velocities**2, axis=1)
    ke_difference = np.abs(calculated_new_ke - total_kinetic_energies)
    
    print(f"   Max KE difference: {ke_difference.max():.2e} g/mol⋅Å²/ps²")
    
    # Calculate atomic groups based on radial distance and boundary distance
    print(f"\n6. Calculating Atomic Groups")
    
    # Use 10 Å (1 nm) as the boundary thickness
    boundary_thickness = 10.0  # Å
    
    # Determine the maximum radius for center groups
    r_max_center = cross_section_half_size - boundary_thickness
    
    # Initialize groups array
    groups = np.zeros(n_atoms, dtype=int)
    
    # Assign boundary groups (0 and 1)
    boundary_mask = dist_to_boundary <= boundary_thickness
    
    if axis_idx == 0:
        upper_half_mask = coordinates[:, 0] > center[0]
    elif axis_idx == 1:
        upper_half_mask = coordinates[:, 1] > center[1]
    else:
        upper_half_mask = coordinates[:, 2] > center[2]
    
    groups[boundary_mask & upper_half_mask] = 0
    groups[boundary_mask & ~upper_half_mask] = 1
    
    # For center atoms, assign based on radial distance (10 Å intervals)
    center_mask = dist_to_boundary > boundary_thickness
    
    if np.any(center_mask):
        n_center_groups = int(np.ceil(r_max_center / 10.0))
        
        for i in range(n_center_groups):
            r_min = i * 10.0  # Å
            r_max = (i + 1) * 10.0  # Å
            
            radial_mask = (radial_distances >= r_min) & (radial_distances < r_max) & center_mask
            groups[radial_mask] = i + 2
        
        # Handle atoms beyond the last group
        beyond_mask = (radial_distances >= n_center_groups * 10.0) & center_mask
        if np.any(beyond_mask):
            groups[beyond_mask] = n_center_groups + 1
    
    # Print group statistics
    unique_groups, group_counts = np.unique(groups, return_counts=True)
    print(f"   Cross-section half size: {cross_section_half_size:.1f} Å")
    print(f"   Max radius for center groups: {r_max_center:.1f} Å")
    print(f"   Number of groups created: {len(unique_groups)}")
    print(f"   Group distribution:")
    for group_id, count in zip(unique_groups, group_counts):
        if group_id == 0:
            print(f"      Group {group_id:3d} (boundary 0-10 Å, upper): {count:8d} atoms")
        elif group_id == 1:
            print(f"      Group {group_id:3d} (boundary 0-10 Å, lower): {count:8d} atoms")
        else:
            r_min = (group_id - 2) * 10.0
            r_max = (group_id - 1) * 10.0
            print(f"      Group {group_id:3d} (radial {r_min:.0f}-{r_max:.0f} Å): {count:8d} atoms")
    
    # Write output
    print(f"\n7. Writing Output")
    print(f"   Output file: {output_file}")
    
    # Read species from original file
    species_list = []
    with open(input_file, 'r') as f:
        lines = f.readlines()
        n_atoms_line1 = int(lines[0].strip())
        for i in range(n_atoms_line1):
            line = lines[2 + i].strip()
            parts = line.split()
            species_list.append(parts[0])
    
    # Determine lattice
    box = u.box
    if len(box.shape) == 1 and len(box) == 12:
        lx, ly, lz = box[0], box[1], box[2]
        lattice = np.array([
            [lx, 0.0, 0.0],
            [0.0, ly, 0.0],
            [0.0, 0.0, lz]
        ], dtype=np.float32)
    else:
        lattice = box.copy()
    
    # Convert velocities back from Å/ps to Å/fs for GPUMD compatibility
    output_velocities = new_velocities / 1000.0
    
    with open(output_file, 'w') as f:
        f.write(f"{n_atoms}\n")
        
        lattice_str = (
            f"{lattice[0, 0]:.12f} {lattice[0, 1]:.12f} {lattice[0, 2]:.12f} "
            f"{lattice[1, 0]:.12f} {lattice[1, 1]:.12f} {lattice[1, 2]:.12f} "
            f"{lattice[2, 0]:.12f} {lattice[2, 1]:.12f} {lattice[2, 2]:.12f}"
        )
        f.write(f'Lattice="{lattice_str}" Properties=species:S:1:pos:R:3:vel:R:3:group:I:1\n')
        
        for i in range(n_atoms):
            species = species_list[i]
            pos = coordinates[i]
            vel = output_velocities[i]
            group = groups[i]
            f.write(
                f"{species} "
                f"{pos[0]:.12f} {pos[1]:.12f} {pos[2]:.12f} "
                f"{vel[0]:.12f} {vel[1]:.12f} {vel[2]:.12f} "
                f"{group}\n"
            )
    
    print(f"   ✓ Successfully wrote structure with velocities and groups")
    
    # Calculate and plot radial temperature distribution
    print(f"\n8. Calculating Temperature Distribution")
    
    # Physical constants
    k_B = 1.380649e-23  # Boltzmann constant (J/K)
    kinetic_units_to_J = 1.66e-23  # g/mol * Å²/ps² to J
    
    initial_kinetic_energies_J = initial_kinetic_energies * kinetic_units_to_J
    final_kinetic_energies_J = total_kinetic_energies * kinetic_units_to_J
    
    initial_temperatures = initial_kinetic_energies_J / (1.5 * k_B)
    final_temperatures = final_kinetic_energies_J / (1.5 * k_B)
    
    print(f"   Initial temperature range: {initial_temperatures.min():.1f} - {initial_temperatures.max():.1f} K")
    print(f"   Final temperature range: {final_temperatures.min():.1f} - {final_temperatures.max():.1f} K")
    print(f"   Average temperature increase: {np.mean(final_temperatures - initial_temperatures):.1f} K")
    print(f"   Maximum temperature increase: {np.max(final_temperatures - initial_temperatures):.1f} K")
    
    # Create radial bins (in Å)
    max_radius = radial_distances.max()
    radius_bins = np.linspace(0, max_radius, 50)
    radius_centers = (radius_bins[:-1] + radius_bins[1:]) / 2
    
    initial_temp_radial = []
    final_temp_radial = []
    temp_increase_radial = []
    atom_count_radial = []
    
    for i in range(len(radius_bins)-1):
        mask = (radial_distances >= radius_bins[i]) & (radial_distances < radius_bins[i+1])
        
        if np.any(mask):
            initial_temp_radial.append(np.mean(initial_temperatures[mask]))
            final_temp_radial.append(np.mean(final_temperatures[mask]))
            temp_increase_radial.append(np.mean(final_temperatures[mask] - initial_temperatures[mask]))
            atom_count_radial.append(np.sum(mask))
        else:
            initial_temp_radial.append(np.nan)
            final_temp_radial.append(np.nan)
            temp_increase_radial.append(np.nan)
            atom_count_radial.append(0)
    
    initial_temp_radial = np.array(initial_temp_radial)
    final_temp_radial = np.array(final_temp_radial)
    temp_increase_radial = np.array(temp_increase_radial)
    atom_count_radial = np.array(atom_count_radial)
    
    # Create temperature radial distribution plot
    print(f"\n9. Generating Temperature Distribution Plot")
    
    matplotlib.rcParams['font.size'] = 12
    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    
    valid_mask = ~np.isnan(final_temp_radial)
    ax.plot(radius_centers[valid_mask], final_temp_radial[valid_mask], 
            'r-', linewidth=3, label='Final Temperature', marker='o', markersize=5)
    ax.plot(radius_centers[valid_mask], initial_temp_radial[valid_mask], 
            'b--', linewidth=2, label='Initial Temperature', alpha=0.7)
    
    ax.set_xlabel('Radial Distance (Å)', fontsize=12)
    ax.set_ylabel('Temperature (K)', fontsize=12)
    ax.set_yscale('log')
    ax.set_title(f'Temperature Radial Distribution (TREKIS, t={time_column}fs)', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Add text annotation
    max_temp_idx = np.nanargmax(final_temp_radial)
    max_temp = final_temp_radial[max_temp_idx]
    max_temp_radius = radius_centers[max_temp_idx]
    
    ax.annotate(f'Max Temperature: {max_temp:.0f} K\n@ r = {max_temp_radius:.1f} Å',
                xy=(max_temp_radius, max_temp), xytext=(max_temp_radius+20, max_temp*0.5),
                arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                fontsize=10, bbox=dict(boxstyle="round,pad=0.3", facecolor='yellow', alpha=0.7))
    
    plt.tight_layout()
    plt.savefig(plot_output, dpi=300, bbox_inches='tight')
    print(f"   ✓ Saved temperature plot: {plot_output}")
    plt.close()
    
    # Save temperature data to JSON
    temperature_data = {
        'input_file': str(input_file),
        'trekis_file': str(trekis_file),
        'time_column_fs': time_column,
        'axis': axis,
        'n_atoms': int(n_atoms),
        'atom_density_per_A3': float(atom_density),
        'energy_scale_factor': float(energy_scale),
        'statistics': {
            'max_energy_density_eV_A3': float(energy_density_at_atoms.max()),
            'max_deposited_energy_eV': float(energy_per_atom.max()),
            'avg_deposited_energy_eV': float(energy_per_atom.mean()),
            'total_deposited_energy_eV': float(energy_per_atom.sum()),
            'initial_temp_min_K': float(initial_temperatures.min()),
            'initial_temp_max_K': float(initial_temperatures.max()),
            'initial_temp_avg_K': float(initial_temperatures.mean()),
            'final_temp_min_K': float(final_temperatures.min()),
            'final_temp_max_K': float(final_temperatures.max()),
            'final_temp_avg_K': float(final_temperatures.mean()),
            'temp_increase_avg_K': float(np.mean(final_temperatures - initial_temperatures)),
            'temp_increase_max_K': float(np.max(final_temperatures - initial_temperatures)),
            'max_velocity_scale_factor': float(velocity_scale_factors.max())
        },
        'radial_temperature_profile': {
            'radius_centers_A': radius_centers.tolist(),
            'initial_temp_radial_K': initial_temp_radial.tolist(),
            'final_temp_radial_K': final_temp_radial.tolist(),
            'temp_increase_radial_K': temp_increase_radial.tolist(),
            'atom_count_radial': atom_count_radial.tolist()
        }
    }
    
    with open(json_output, 'w') as f:
        json.dump(temperature_data, f, indent=2)
    print(f"   ✓ Saved temperature data: {json_output}")
    
    # Print top hottest intervals
    print(f"\n   Top 5 Hottest Radial Intervals:")
    top_temp_indices = np.argsort(final_temp_radial)[-5:][::-1]
    for i, idx in enumerate(top_temp_indices):
        if not np.isnan(final_temp_radial[idx]):
            print(f"      {i+1}. Radius: {radius_centers[idx]:.1f} Å, Temperature: {final_temp_radial[idx]:.0f} K, Atoms: {atom_count_radial[idx]}")
    
    # Summary statistics
    print(f"\n" + "=" * 60)
    print(f"Summary")
    print(f"=" * 60)
    print(f"   Total atoms: {n_atoms}")
    print(f"   Central axis: {axis_name}")
    print(f"   Atomic number density: {atom_density:.6f} atoms/Å³")
    print(f"   Energy scaling factor: {energy_scale:.4f}")
    print(f"   Max energy density: {energy_density_at_atoms.max():.6e} eV/Å³")
    print(f"   Max deposited energy: {energy_per_atom.max():.4f} eV")
    print(f"   Avg deposited energy: {energy_per_atom.mean():.4f} eV")
    print(f"   Total deposited energy: {energy_per_atom.sum():.2f} eV")
    print(f"   Max final temperature: {final_temperatures.max():.0f} K")
    print(f"   Avg final temperature: {final_temperatures.mean():.0f} K")
    print(f"   Max velocity increase factor: {velocity_scale_factors.max():.2f}x")
    print(f"   Output structure: {output_file}")
    print(f"   Output plot: {plot_output}")
    print(f"   Output data: {json_output}")
    print(f"=" * 60)


def initialize_velocities(masses, temperature):
    """
    Initialize velocities from Maxwell-Boltzmann distribution.
    
    Parameters
    ----------
    masses : np.ndarray
        Atomic masses in g/mol
    temperature : float
        Temperature in Kelvin
    
    Returns
    -------
    velocities : np.ndarray
        Velocities in Å/ps
    """
    k_B = 0.831446  # g⋅Å²/(ps²⋅mol⋅K)
    
    n_atoms = len(masses)
    np.random.seed(42)
    velocities = np.zeros((n_atoms, 3))
    
    for i in range(n_atoms):
        sigma = np.sqrt(k_B * temperature / masses[i])
        velocities[i] = np.random.normal(0, sigma, 3)
    
    # Remove center-of-mass velocity
    total_momentum = np.sum(masses[:, np.newaxis] * velocities, axis=0)
    total_mass = np.sum(masses)
    com_velocity = total_momentum / total_mass
    velocities -= com_velocity
    
    return velocities


def main():
    """Main function to parse arguments and apply thermal spike."""
    parser = argparse.ArgumentParser(
        description='Apply thermal spike velocity distribution using TREKIS data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Apply thermal spike along Z-axis using TREKIS data (100fs)
  uv run python apply_thermal_spike_trekis.py input.xyz trekis/Ta_E_30.00_MeV_100.00_fs/Radial_Track_energy[eV_A^-3].txt output_dir/ --axis z
  
  # Use a different time column
  uv run python apply_thermal_spike_trekis.py input.xyz trekis_data.txt output_dir/ --axis z --time 10.00
  
  # Specify atomic density manually
  uv run python apply_thermal_spike_trekis.py input.xyz trekis_data.txt output_dir/ --axis z --density 0.095
  
  # Scale energy deposition by a factor (e.g., 0.5 for half energy)
  uv run python apply_thermal_spike_trekis.py input.xyz trekis_data.txt output_dir/ --axis z -k 0.5

Notes:
  - TREKIS provides energy density [eV/Å³], which is converted to per-atom energy
  - The conversion uses: E_atom = ε(r) / n_atom
  - If --density is not specified, it is calculated from the input structure
  - Default time column is 100.00fs (use --time to change)
  - Atomic groups are assigned based on position:
    * Group 0: boundary atoms (≤10 Å from edge) in upper half along axis
    * Group 1: boundary atoms (≤10 Å from edge) in lower half along axis
    * Groups 2-N+1: center atoms in 10 Å radial intervals from axis
        """
    )
    
    parser.add_argument('input', type=str,
                       help='Input XYZ file path')
    parser.add_argument('trekis', type=str,
                       help='TREKIS energy deposition file (Radial_Track_energy[eV_A^-3].txt)')
    parser.add_argument('output_dir', type=str,
                       help='Output directory path (files will be auto-named)')
    parser.add_argument('--axis', type=str, default='z', choices=['x', 'y', 'z'],
                       help='Central axis for radial distribution (default: z)')
    parser.add_argument('--temp', type=float, default=300.0,
                       help='Initial temperature in Kelvin if no velocities present (default: 300)')
    parser.add_argument('--time', type=str, default='100.00',
                       help='Time point to use from TREKIS data in fs (default: 100.00)')
    parser.add_argument('--density', type=float, default=None,
                       help='Atomic number density in atoms/Å³ (default: calculate from structure)')
    parser.add_argument('-k', '--scale', type=float, default=1.0,
                       help='Energy scaling factor (default: 1.0)')
    
    args = parser.parse_args()
    
    # Check if input file exists
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)
    
    # Check if TREKIS file exists
    trekis_path = Path(args.trekis)
    if not trekis_path.exists():
        print(f"Error: TREKIS file not found: {args.trekis}")
        sys.exit(1)
    
    # Run thermal spike application
    try:
        apply_thermal_spike_trekis(
            args.input, 
            args.trekis, 
            args.output_dir, 
            axis=args.axis,
            initial_temp=args.temp,
            time_column=args.time,
            atom_density=args.density,
            energy_scale=args.scale
        )
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
