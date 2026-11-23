#!/usr/bin/env python3
"""
Apply Thermal Spike Velocity Distribution to LAMMPS Data File using TREKIS Data

This script reads a LAMMPS data file (real units), applies velocity distribution
based on TREKIS energy deposition data (Radial_Track_energy[eV_A^-3].txt), and writes
the output data file with updated velocities.

TREKIS data format:
  - First column: Radius [Å]
  - Remaining columns: Energy density [eV/Å³] at different times
  - Default: uses the 100fs column (last column)

Unit conversion:
  - TREKIS gives energy density ε(r) [eV/Å³]
  - Per-atom energy: E_atom = ε(r) / n_atom [eV]
  - where n_atom is the atomic number density [atoms/Å³]

LAMMPS real unit conventions:
  - Distance: Å, Time: fs, Velocity: Å/fs
  - Mass: g/mol (amu), Energy: kcal/mol
  - Internal calculations use Å/ps for consistency with unit conversion constants

Output strategy:
  Since MDemon can read but not write LAMMPS data files, this script uses a
  streaming copy approach: the original file is copied line-by-line, with only
  the Velocities section replaced. This preserves all data (molecule IDs, charges,
  image flags, topology) that MDemon does not expose.

Usage:
    uv run python apply_thermal_spike_lammps.py model.data trekis_data.txt output_dir/ --axis z
    uv run python apply_thermal_spike_lammps.py model.data trekis_data.txt output_dir/ --axis z --time 10.00
    uv run python apply_thermal_spike_lammps.py model.data trekis_data.txt output_dir/ --axis z -k 0.5
"""

import argparse
import json
import numpy as np
import sys
from pathlib import Path
from scipy.interpolate import interp1d
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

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

            if line.startswith('#'):
                parts = line.split()
                for i, part in enumerate(parts):
                    if time_column in part:
                        column_idx = i
                        print(f"   Found time column '{part}' at index {i}")
                        break
                if column_idx is None:
                    column_idx = len(parts) - 1
                    print(f"   Time '{time_column}' not found, using last column (index {column_idx})")
                continue

            parts = line.split()
            if len(parts) >= column_idx + 1:
                try:
                    radius_list.append(float(parts[0]))
                    energy_list.append(float(parts[column_idx]))
                except ValueError:
                    continue

    return np.array(radius_list), np.array(energy_list)


def initialize_velocities(masses, temperature):
    """
    Initialize velocities from Maxwell-Boltzmann distribution.

    Parameters
    ----------
    masses : np.ndarray
        Atomic masses in g/mol (amu)
    temperature : float
        Temperature in Kelvin

    Returns
    -------
    velocities : np.ndarray
        Velocities in Å/ps
    """
    k_B = 0.831446  # g·Å²/(ps²·mol·K)

    n_atoms = len(masses)
    np.random.seed(42)
    velocities = np.zeros((n_atoms, 3))

    for i in range(n_atoms):
        sigma = np.sqrt(k_B * temperature / masses[i])
        velocities[i] = np.random.normal(0, sigma, 3)

    total_momentum = np.sum(masses[:, np.newaxis] * velocities, axis=0)
    com_velocity = total_momentum / np.sum(masses)
    velocities -= com_velocity

    return velocities


def _looks_like_integer_token(token):
    """Return True if token is an integer literal (no decimal/exponent)."""
    if '.' in token or 'e' in token.lower():
        return False
    try:
        int(token)
        return True
    except ValueError:
        return False


def write_lammps_data_file(input_file, output_file, new_velocities_dict,
                            new_coords_dict=None, reset_image_flags=False):
    """
    Write LAMMPS data file by streaming the original and replacing values.

    Copies the original file line-by-line, preserving all sections (Atoms with
    molecule IDs, charges, topology, etc.). The Velocities section values are
    replaced using ``new_velocities_dict``. If ``new_coords_dict`` is provided,
    atom coordinates in the Atoms section are replaced as well; the last three
    columns are detected as image flags if they are integer-valued, and are
    zeroed when ``reset_image_flags`` is True.

    Parameters
    ----------
    input_file : str
        Path to original LAMMPS data file
    output_file : str
        Path to output LAMMPS data file
    new_velocities_dict : dict
        Mapping of atom_id (int) -> (vx, vy, vz) in Å/fs
    new_coords_dict : dict or None
        Mapping of atom_id (int) -> (x, y, z) in Å. If None, Atoms section is
        copied unchanged.
    reset_image_flags : bool
        If True, reset image flags (ix iy iz) to 0 when present.

    Returns
    -------
    tuple
        (n_velocities_written, n_coords_written)
    """
    STATE_COPY = 0
    STATE_VEL_BLANK = 1
    STATE_VEL_DATA = 2
    STATE_ATOMS_BLANK = 3
    STATE_ATOMS_DATA = 4

    state = STATE_COPY
    vel_count = 0
    coord_count = 0
    replace_coords = new_coords_dict is not None

    with open(input_file) as fin, open(output_file, 'w') as fout:
        for line in fin:
            stripped = line.strip()
            keyword = stripped.split('#', 1)[0].strip() if stripped else ''

            if state == STATE_COPY:
                fout.write(line)
                if keyword == 'Velocities':
                    state = STATE_VEL_BLANK
                elif keyword == 'Atoms' and replace_coords:
                    state = STATE_ATOMS_BLANK

            elif state == STATE_VEL_BLANK:
                fout.write(line)
                if stripped == '':
                    state = STATE_VEL_DATA

            elif state == STATE_VEL_DATA:
                if stripped == '':
                    fout.write(line)
                    state = STATE_COPY
                    continue

                parts = stripped.split()
                try:
                    atom_id = int(parts[0])
                except (ValueError, IndexError):
                    fout.write(line)
                    state = STATE_COPY
                    continue

                if atom_id in new_velocities_dict:
                    vx, vy, vz = new_velocities_dict[atom_id]
                    fout.write(f"{atom_id} {vx!r} {vy!r} {vz!r}\n")
                    vel_count += 1
                else:
                    fout.write(line)

            elif state == STATE_ATOMS_BLANK:
                fout.write(line)
                if stripped == '':
                    state = STATE_ATOMS_DATA

            elif state == STATE_ATOMS_DATA:
                if stripped == '':
                    fout.write(line)
                    state = STATE_COPY
                    continue

                parts = stripped.split()
                try:
                    atom_id = int(parts[0])
                except (ValueError, IndexError):
                    fout.write(line)
                    state = STATE_COPY
                    continue

                if atom_id in new_coords_dict:
                    has_image = (
                        len(parts) >= 8 and
                        all(_looks_like_integer_token(p) for p in parts[-3:]))

                    if has_image:
                        prefix = parts[:-6]
                        image_tokens = (['0', '0', '0']
                                        if reset_image_flags else parts[-3:])
                    else:
                        prefix = parts[:-3]
                        image_tokens = []

                    x, y, z = new_coords_dict[atom_id]
                    new_parts = prefix + [repr(float(x)),
                                          repr(float(y)),
                                          repr(float(z))] + image_tokens
                    fout.write(' '.join(new_parts) + '\n')
                    coord_count += 1
                else:
                    fout.write(line)

    return vel_count, coord_count


def apply_thermal_spike_lammps(input_file, trekis_file, output_dir, axis='z',
                                initial_temp=300.0, time_column='100.00',
                                atom_density=None, energy_scale=1.0,
                                translate_distance_nm=0.0,
                                translate_direction=(1.0, 0.0, 0.0)):
    """
    Apply thermal spike velocity distribution using TREKIS data to LAMMPS model.

    Parameters
    ----------
    input_file : str or Path
        Path to input LAMMPS data file (real units)
    trekis_file : str or Path
        Path to TREKIS energy deposition file
    output_dir : str or Path
        Output directory
    axis : str
        Central axis for radial distribution ('x', 'y', or 'z')
    initial_temp : float
        Initial temperature in K (used if no velocities in file)
    time_column : str
        Time point from TREKIS data (default: '100.00' for 100fs)
    atom_density : float or None
        Atomic number density [atoms/Å³]. If None, calculated from structure.
    energy_scale : float
        Energy scaling factor (default: 1.0)
    translate_distance_nm : float
        Rigid-body translation distance applied to all atoms before the thermal
        spike, in nm (default: 0.0, no translation). After translation, atoms
        are wrapped back into the simulation box and their image flags (if
        present in the input file) are reset to 0.
    translate_direction : sequence of three floats
        Translation direction vector (will be normalized). Default: (1, 0, 0).
    """
    print("=" * 60)
    print("Applying Thermal Spike to LAMMPS Data File (TREKIS)")
    print("=" * 60)

    axis = axis.lower()
    if axis not in ['x', 'y', 'z']:
        raise ValueError(f"Invalid axis '{axis}'. Must be 'x', 'y', or 'z'.")
    axis_idx = {'x': 0, 'y': 1, 'z': 2}[axis]
    axis_name = f"{axis.upper()}-axis"

    # --- Output paths ---
    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    input_basename = Path(input_file).stem
    trekis_parent = Path(trekis_file).parent.name
    ion_info = trekis_parent.replace('_E_', '_').replace('_fs', 'fs')
    output_basename = f"{input_basename}_{ion_info}_{axis}axis_trekis"

    output_file = output_dir_path / f"{output_basename}.data"
    plot_output = output_dir_path / f"{output_basename}_temperature_radial.png"
    json_output = output_dir_path / f"{output_basename}_temperature_data.json"
    group_output = output_dir_path / f"{output_basename}_groups.txt"

    print(f"\nOutput files will be generated:")
    print(f"   Data file: {output_file.name}")
    print(f"   Plot:      {plot_output.name}")
    print(f"   JSON:      {json_output.name}")
    print(f"   Groups:    {group_output.name}")

    # =========================================================
    # 1. Read TREKIS data
    # =========================================================
    print(f"\n1. Reading TREKIS Energy Deposition Data")
    print(f"   TREKIS file: {trekis_file}")
    print(f"   Time point: {time_column} fs")

    radius_angstrom, energy_density = parse_trekis_file(trekis_file, time_column)

    print(f"   Number of radial points: {len(radius_angstrom)}")
    print(f"   Radial range: {radius_angstrom.min():.1f} - {radius_angstrom.max():.1f} Å")
    print(f"   Energy density range: {energy_density.min():.6e} - {energy_density.max():.6e} eV/Å³")

    # =========================================================
    # 2. Read structure with MDemon
    # =========================================================
    print(f"\n2. Reading LAMMPS Data File with MDemon")
    print(f"   Input file: {input_file}")

    u = md.Universe(str(input_file))
    atoms = u.atoms
    n_atoms = len(atoms)
    box = u.box

    print(f"   Number of atoms: {n_atoms}")
    print(f"   Box: {box}")

    coordinates = atoms.coordinate  # (N, 3) in Å

    print(f"   Extracting per-atom masses and IDs...")
    masses = np.array([a.mass for a in atoms])     # g/mol (amu)
    atom_ids = np.array([a.id for a in atoms])     # LAMMPS atom IDs

    # MDemon box for LAMMPS orthogonal: float32[12]
    # [lx, ly, lz, 90, 90, 90, xlo, xhi, ylo, yhi, zlo, zhi]
    if len(box.shape) == 1 and len(box) >= 12:
        box_lx, box_ly, box_lz = float(box[0]), float(box[1]), float(box[2])
        x_lo, x_hi = float(box[6]), float(box[7])
        y_lo, y_hi = float(box[8]), float(box[9])
        z_lo, z_hi = float(box[10]), float(box[11])
    elif len(box.shape) == 2:
        # Triclinic box matrix
        box_lx = float(box[0, 0])
        box_ly = float(box[1, 1])
        box_lz = float(box[2, 2])
        x_lo, x_hi = 0.0, box_lx
        y_lo, y_hi = 0.0, box_ly
        z_lo, z_hi = 0.0, box_lz
    else:
        box_lx, box_ly, box_lz = float(box[0]), float(box[1]), float(box[2])
        x_lo, x_hi = 0.0, box_lx
        y_lo, y_hi = 0.0, box_ly
        z_lo, z_hi = 0.0, box_lz

    center = np.array([(x_lo + x_hi) / 2.0,
                        (y_lo + y_hi) / 2.0,
                        (z_lo + z_hi) / 2.0])

    print(f"   Box dimensions: {box_lx:.3f} x {box_ly:.3f} x {box_lz:.3f} Å")
    print(f"   Box center: [{center[0]:.3f}, {center[1]:.3f}, {center[2]:.3f}] Å")
    print(f"   Central axis: {axis_name}")

    # =========================================================
    # 2b. Optional rigid-body translation + periodic wrap
    # =========================================================
    translate_direction_arr = np.asarray(translate_direction, dtype=float)
    translate_distance_A = float(translate_distance_nm) * 10.0  # nm → Å
    translation_applied = False
    coords_modified = None

    if translate_distance_A != 0.0:
        dir_norm = np.linalg.norm(translate_direction_arr)
        if dir_norm == 0.0:
            raise ValueError(
                "translate_direction must be a non-zero vector when "
                "translate_distance_nm != 0")
        direction_unit = translate_direction_arr / dir_norm
        translation_vector = direction_unit * translate_distance_A

        print(f"\n2b. Applying Rigid-Body Translation + Wrap")
        print(f"   Distance: {translate_distance_nm:.4f} nm "
              f"({translate_distance_A:.3f} Å)")
        print(f"   Direction (input): "
              f"[{translate_direction_arr[0]:.4f}, "
              f"{translate_direction_arr[1]:.4f}, "
              f"{translate_direction_arr[2]:.4f}]")
        print(f"   Direction (unit):  "
              f"[{direction_unit[0]:.4f}, {direction_unit[1]:.4f}, "
              f"{direction_unit[2]:.4f}]")
        print(f"   Translation vector: "
              f"[{translation_vector[0]:.3f}, {translation_vector[1]:.3f}, "
              f"{translation_vector[2]:.3f}] Å")

        shifted = coordinates + translation_vector[np.newaxis, :]
        shifted[:, 0] = ((shifted[:, 0] - x_lo) % box_lx) + x_lo
        shifted[:, 1] = ((shifted[:, 1] - y_lo) % box_ly) + y_lo
        shifted[:, 2] = ((shifted[:, 2] - z_lo) % box_lz) + z_lo

        print(f"   Original coord ranges: "
              f"x[{coordinates[:,0].min():.2f}, {coordinates[:,0].max():.2f}] "
              f"y[{coordinates[:,1].min():.2f}, {coordinates[:,1].max():.2f}] "
              f"z[{coordinates[:,2].min():.2f}, {coordinates[:,2].max():.2f}] Å")
        print(f"   Wrapped  coord ranges: "
              f"x[{shifted[:,0].min():.2f}, {shifted[:,0].max():.2f}] "
              f"y[{shifted[:,1].min():.2f}, {shifted[:,1].max():.2f}] "
              f"z[{shifted[:,2].min():.2f}, {shifted[:,2].max():.2f}] Å")
        print(f"   Image flags will be reset to 0 in the output Atoms section")

        coords_modified = shifted
        coordinates = shifted
        translation_applied = True
    else:
        print(f"   No rigid-body translation requested "
              f"(translate_distance_nm = 0)")

    # Velocities: LAMMPS real units are Å/fs → convert to Å/ps for calculation
    try:
        velocities_raw = atoms.velocity  # (N, 3) in Å/fs
        velocities = velocities_raw * 1000.0  # Å/fs → Å/ps
        has_initial_velocity = True
    except Exception:
        velocities = initialize_velocities(masses, initial_temp)
        has_initial_velocity = False

    print(f"   Initial velocities: "
          f"{'Present (converted Å/fs → Å/ps)' if has_initial_velocity else f'Generated (T={initial_temp}K)'}")

    # Atom density
    if atom_density is None:
        volume = box_lx * box_ly * box_lz
        atom_density = n_atoms / volume
        print(f"   Calculated atom density: {atom_density:.6f} atoms/Å³")
    else:
        print(f"   Specified atom density: {atom_density:.6f} atoms/Å³")

    # =========================================================
    # 3. Calculate radial distances from the central axis
    # =========================================================
    print(f"\n3. Calculating Radial Distances")

    if axis_idx == 0:  # X-axis
        radial_distances = np.sqrt(
            (coordinates[:, 1] - center[1])**2 +
            (coordinates[:, 2] - center[2])**2)
        dist_to_edge_a = np.minimum(np.abs(coordinates[:, 1] - y_hi),
                                     np.abs(coordinates[:, 1] - y_lo))
        dist_to_edge_b = np.minimum(np.abs(coordinates[:, 2] - z_hi),
                                     np.abs(coordinates[:, 2] - z_lo))
        cross_section_half = min(box_ly, box_lz) / 2.0
    elif axis_idx == 1:  # Y-axis
        radial_distances = np.sqrt(
            (coordinates[:, 0] - center[0])**2 +
            (coordinates[:, 2] - center[2])**2)
        dist_to_edge_a = np.minimum(np.abs(coordinates[:, 0] - x_hi),
                                     np.abs(coordinates[:, 0] - x_lo))
        dist_to_edge_b = np.minimum(np.abs(coordinates[:, 2] - z_hi),
                                     np.abs(coordinates[:, 2] - z_lo))
        cross_section_half = min(box_lx, box_lz) / 2.0
    else:  # Z-axis
        radial_distances = np.sqrt(
            (coordinates[:, 0] - center[0])**2 +
            (coordinates[:, 1] - center[1])**2)
        dist_to_edge_a = np.minimum(np.abs(coordinates[:, 0] - x_hi),
                                     np.abs(coordinates[:, 0] - x_lo))
        dist_to_edge_b = np.minimum(np.abs(coordinates[:, 1] - y_hi),
                                     np.abs(coordinates[:, 1] - y_lo))
        cross_section_half = min(box_lx, box_ly) / 2.0

    dist_to_boundary = np.minimum(dist_to_edge_a, dist_to_edge_b)

    print(f"   Radial distance range: {radial_distances.min():.3f} - {radial_distances.max():.3f} Å")
    print(f"   Distance to boundary range: {dist_to_boundary.min():.3f} - {dist_to_boundary.max():.3f} Å")

    # =========================================================
    # 4. Interpolate energy density → per-atom energy
    # =========================================================
    print(f"\n4. Interpolating Energy Density and Converting to Per-Atom Energy")

    interp_func = interp1d(radius_angstrom, energy_density, kind='linear',
                           bounds_error=False,
                           fill_value=(energy_density[0], 0.0))

    energy_density_at_atoms = interp_func(radial_distances)
    energy_density_at_atoms = np.nan_to_num(energy_density_at_atoms, nan=0.0)
    energy_density_at_atoms = np.maximum(energy_density_at_atoms, 0.0)

    # E_atom = ε(r) / n_atom * k  [eV]
    energy_per_atom = (energy_density_at_atoms / atom_density) * energy_scale

    print(f"   Energy density at atoms: {energy_density_at_atoms.min():.6e} - "
          f"{energy_density_at_atoms.max():.6e} eV/Å³")
    print(f"   Energy scaling factor: {energy_scale:.4f}")
    print(f"   Per-atom energy range: {energy_per_atom.min():.4f} - {energy_per_atom.max():.4f} eV")
    print(f"   Total deposited energy: {energy_per_atom.sum():.2f} eV")

    # =========================================================
    # 5. Calculate new velocities
    # =========================================================
    print(f"\n5. Calculating New Velocities")

    # KE in g/mol·Å²/ps²
    initial_kinetic_energies = 0.5 * masses * np.sum(velocities**2, axis=1)

    # 1 eV ≈ 9.6485×10³ g/mol·Å²/ps²
    eV_to_kinetic_units = 9.6485e3
    deposited_energy_kinetic = energy_per_atom * eV_to_kinetic_units

    total_kinetic_energies = initial_kinetic_energies + deposited_energy_kinetic

    print(f"   Initial KE range: {initial_kinetic_energies.min():.2e} - "
          f"{initial_kinetic_energies.max():.2e} g/mol·Å²/ps²")
    print(f"   Deposited E range: {deposited_energy_kinetic.min():.2e} - "
          f"{deposited_energy_kinetic.max():.2e} g/mol·Å²/ps²")
    print(f"   Total KE range: {total_kinetic_energies.min():.2e} - "
          f"{total_kinetic_energies.max():.2e} g/mol·Å²/ps²")

    new_velocity_magnitudes = np.sqrt(2 * total_kinetic_energies / masses)
    old_velocity_magnitudes = np.sqrt(np.sum(velocities**2, axis=1))

    velocity_scale_factors = np.divide(
        new_velocity_magnitudes, old_velocity_magnitudes,
        out=np.zeros_like(new_velocity_magnitudes),
        where=old_velocity_magnitudes != 0)

    zero_velocity_mask = old_velocity_magnitudes == 0
    n_zero_velocity = np.sum(zero_velocity_mask)

    print(f"   Atoms with zero velocity: {n_zero_velocity}")
    print(f"   Old |v| range: {old_velocity_magnitudes.min():.2e} - "
          f"{old_velocity_magnitudes.max():.2e} Å/ps")
    print(f"   New |v| range: {new_velocity_magnitudes.min():.2e} - "
          f"{new_velocity_magnitudes.max():.2e} Å/ps")

    if n_zero_velocity < n_atoms:
        valid_sf = velocity_scale_factors[~zero_velocity_mask]
        print(f"   Velocity scale factor range: {valid_sf.min():.2e} - {valid_sf.max():.2e}")

    new_velocities = velocities.copy()
    new_velocities[~zero_velocity_mask] = (
        velocities[~zero_velocity_mask] *
        velocity_scale_factors[~zero_velocity_mask, np.newaxis])

    if n_zero_velocity > 0:
        np.random.seed(42)
        random_directions = np.random.randn(n_zero_velocity, 3)
        random_directions /= np.linalg.norm(random_directions, axis=1)[:, np.newaxis]
        new_velocities[zero_velocity_mask] = (
            random_directions *
            new_velocity_magnitudes[zero_velocity_mask, np.newaxis])

    # Verify
    calculated_new_ke = 0.5 * masses * np.sum(new_velocities**2, axis=1)
    ke_diff = np.abs(calculated_new_ke - total_kinetic_energies)
    print(f"   Max KE difference: {ke_diff.max():.2e} g/mol·Å²/ps²")

    # =========================================================
    # 6. Assign atomic groups
    # =========================================================
    print(f"\n6. Calculating Atomic Groups")

    boundary_thickness = 10.0  # Å
    r_max_center = cross_section_half - boundary_thickness

    groups = np.zeros(n_atoms, dtype=int)

    boundary_mask = dist_to_boundary <= boundary_thickness

    if axis_idx == 0:
        upper_half_mask = coordinates[:, 0] > center[0]
    elif axis_idx == 1:
        upper_half_mask = coordinates[:, 1] > center[1]
    else:
        upper_half_mask = coordinates[:, 2] > center[2]

    groups[boundary_mask & upper_half_mask] = 0
    groups[boundary_mask & ~upper_half_mask] = 1

    center_mask = dist_to_boundary > boundary_thickness
    if np.any(center_mask):
        n_center_groups = int(np.ceil(r_max_center / 10.0))

        for i in range(n_center_groups):
            r_min = i * 10.0
            r_max = (i + 1) * 10.0
            radial_mask = (radial_distances >= r_min) & (radial_distances < r_max) & center_mask
            groups[radial_mask] = i + 2

        beyond_mask = (radial_distances >= n_center_groups * 10.0) & center_mask
        if np.any(beyond_mask):
            groups[beyond_mask] = n_center_groups + 1

    unique_groups, group_counts = np.unique(groups, return_counts=True)
    print(f"   Cross-section half size: {cross_section_half:.1f} Å")
    print(f"   Max radius for center groups: {r_max_center:.1f} Å")
    print(f"   Number of groups: {len(unique_groups)}")
    print(f"   Group distribution:")
    for group_id, count in zip(unique_groups, group_counts):
        if group_id == 0:
            label = "boundary 0-10 Å, upper"
        elif group_id == 1:
            label = "boundary 0-10 Å, lower"
        else:
            r_lo = (group_id - 2) * 10.0
            r_hi = (group_id - 1) * 10.0
            label = f"radial {r_lo:.0f}-{r_hi:.0f} Å"
        print(f"      Group {group_id:3d} ({label}): {count:8d} atoms")

    # =========================================================
    # 7. Write output LAMMPS data file (stream-copy + replace velocities)
    # =========================================================
    print(f"\n7. Writing LAMMPS Data File")
    print(f"   Output file: {output_file}")

    # Convert Å/ps back to Å/fs for LAMMPS real units
    output_velocities = new_velocities / 1000.0

    vel_dict = {}
    for i in range(n_atoms):
        vel_dict[int(atom_ids[i])] = (
            float(output_velocities[i, 0]),
            float(output_velocities[i, 1]),
            float(output_velocities[i, 2]))

    coords_dict = None
    if translation_applied:
        coords_dict = {}
        for i in range(n_atoms):
            coords_dict[int(atom_ids[i])] = (
                float(coords_modified[i, 0]),
                float(coords_modified[i, 1]),
                float(coords_modified[i, 2]))

    n_vel_written, n_coord_written = write_lammps_data_file(
        str(input_file), str(output_file), vel_dict,
        new_coords_dict=coords_dict,
        reset_image_flags=translation_applied)
    print(f"   Velocities written: {n_vel_written} / {n_atoms}")
    if translation_applied:
        print(f"   Coordinates written: {n_coord_written} / {n_atoms}")

    # =========================================================
    # 8. Write group assignment file
    # =========================================================
    print(f"\n8. Writing Group Assignment File")
    print(f"   File: {group_output}")

    with open(group_output, 'w') as f:
        f.write("# Thermal spike group assignments\n")
        f.write("# Group 0: boundary atoms (<=10 Å from edge), upper half along axis\n")
        f.write("# Group 1: boundary atoms (<=10 Å from edge), lower half along axis\n")
        f.write("# Groups 2+: center atoms in 10 Å radial intervals from axis\n")
        f.write("# Columns: atom_id group_id\n")
        for i in range(n_atoms):
            f.write(f"{int(atom_ids[i])} {groups[i]}\n")

    print(f"   Saved group assignments for {n_atoms} atoms")

    # =========================================================
    # 9. Calculate temperature distribution
    # =========================================================
    print(f"\n9. Calculating Temperature Distribution")

    k_B = 1.380649e-23  # J/K
    kinetic_units_to_J = 1.66054e-23  # g/mol·Å²/ps² → J (per particle)

    initial_temperatures = (initial_kinetic_energies * kinetic_units_to_J) / (1.5 * k_B)
    final_temperatures = (total_kinetic_energies * kinetic_units_to_J) / (1.5 * k_B)

    print(f"   Initial temperature range: {initial_temperatures.min():.1f} - "
          f"{initial_temperatures.max():.1f} K")
    print(f"   Final temperature range: {final_temperatures.min():.1f} - "
          f"{final_temperatures.max():.1f} K")
    print(f"   Average temperature increase: {np.mean(final_temperatures - initial_temperatures):.1f} K")
    print(f"   Maximum temperature increase: {np.max(final_temperatures - initial_temperatures):.1f} K")

    # Radial binning
    max_radius = radial_distances.max()
    radius_bins = np.linspace(0, max_radius, 50)
    radius_centers = (radius_bins[:-1] + radius_bins[1:]) / 2

    initial_temp_radial = []
    final_temp_radial = []
    temp_increase_radial = []
    atom_count_radial = []

    for i in range(len(radius_bins) - 1):
        mask = (radial_distances >= radius_bins[i]) & (radial_distances < radius_bins[i + 1])
        if np.any(mask):
            initial_temp_radial.append(np.mean(initial_temperatures[mask]))
            final_temp_radial.append(np.mean(final_temperatures[mask]))
            temp_increase_radial.append(np.mean(
                final_temperatures[mask] - initial_temperatures[mask]))
            atom_count_radial.append(int(np.sum(mask)))
        else:
            initial_temp_radial.append(np.nan)
            final_temp_radial.append(np.nan)
            temp_increase_radial.append(np.nan)
            atom_count_radial.append(0)

    initial_temp_radial = np.array(initial_temp_radial)
    final_temp_radial = np.array(final_temp_radial)
    temp_increase_radial = np.array(temp_increase_radial)
    atom_count_radial = np.array(atom_count_radial)

    # =========================================================
    # 10. Plot temperature distribution
    # =========================================================
    print(f"\n10. Generating Temperature Distribution Plot")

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
    ax.set_title(f'Temperature Radial Distribution (TREKIS, t={time_column}fs)',
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    max_temp_idx = np.nanargmax(final_temp_radial)
    max_temp = final_temp_radial[max_temp_idx]
    max_temp_radius = radius_centers[max_temp_idx]

    ax.annotate(
        f'Max Temperature: {max_temp:.0f} K\n@ r = {max_temp_radius:.1f} Å',
        xy=(max_temp_radius, max_temp),
        xytext=(max_temp_radius + 20, max_temp * 0.5),
        arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.3", facecolor='yellow', alpha=0.7))

    plt.tight_layout()
    plt.savefig(plot_output, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"   Saved temperature plot: {plot_output}")

    # =========================================================
    # 11. Save temperature data to JSON
    # =========================================================
    temperature_data = {
        'input_file': str(input_file),
        'trekis_file': str(trekis_file),
        'time_column_fs': time_column,
        'axis': axis,
        'units': 'LAMMPS real (Å, fs, g/mol, kcal/mol)',
        'n_atoms': int(n_atoms),
        'atom_density_per_A3': float(atom_density),
        'energy_scale_factor': float(energy_scale),
        'translation': {
            'applied': bool(translation_applied),
            'distance_nm': float(translate_distance_nm),
            'distance_A': float(translate_distance_A),
            'direction_input': [float(v) for v in translate_direction_arr],
        },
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
            'max_velocity_scale_factor': float(velocity_scale_factors.max()),
        },
        'radial_temperature_profile': {
            'radius_centers_A': radius_centers.tolist(),
            'initial_temp_radial_K': initial_temp_radial.tolist(),
            'final_temp_radial_K': final_temp_radial.tolist(),
            'temp_increase_radial_K': temp_increase_radial.tolist(),
            'atom_count_radial': atom_count_radial.tolist(),
        }
    }

    with open(json_output, 'w') as f:
        json.dump(temperature_data, f, indent=2)
    print(f"   Saved temperature data: {json_output}")

    # Top 5 hottest intervals
    print(f"\n   Top 5 Hottest Radial Intervals:")
    top_indices = np.argsort(final_temp_radial)[-5:][::-1]
    for rank, idx in enumerate(top_indices):
        if not np.isnan(final_temp_radial[idx]):
            print(f"      {rank+1}. Radius: {radius_centers[idx]:.1f} Å, "
                  f"Temperature: {final_temp_radial[idx]:.0f} K, "
                  f"Atoms: {atom_count_radial[idx]}")

    # =========================================================
    # Summary
    # =========================================================
    print(f"\n{'=' * 60}")
    print("Summary")
    print(f"{'=' * 60}")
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
    print(f"   Output data file: {output_file}")
    print(f"   Output plot: {plot_output}")
    print(f"   Output JSON: {json_output}")
    print(f"   Output groups: {group_output}")
    print(f"{'=' * 60}")


def main():
    """Main function to parse arguments and apply thermal spike."""
    parser = argparse.ArgumentParser(
        description='Apply thermal spike velocity distribution to LAMMPS data file '
                    'using TREKIS energy deposition data',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Apply thermal spike along Z-axis using TREKIS data (100fs)
  uv run python apply_thermal_spike_lammps.py model.data trekis/Radial_Track_energy.txt output/ --axis z

  # Use a different time column
  uv run python apply_thermal_spike_lammps.py model.data trekis_data.txt output/ --axis z --time 10.00

  # Specify atomic density manually
  uv run python apply_thermal_spike_lammps.py model.data trekis_data.txt output/ --axis z --density 0.095

  # Scale energy deposition by a factor
  uv run python apply_thermal_spike_lammps.py model.data trekis_data.txt output/ --axis z -k 0.5

  # Translate all atoms 5 nm along [1 1 0] (wrap into box) before thermal spike
  uv run python apply_thermal_spike_lammps.py model.data trekis_data.txt output/ \
      --axis z --translate-distance 5.0 --translate-direction 1 1 0

Notes:
  - Input must be a LAMMPS data file with 'real' units
  - TREKIS provides energy density [eV/Å³], converted to per-atom energy
  - Velocities are read/written in Å/fs (LAMMPS real convention)
  - Output data file preserves all original sections (atoms, topology, etc.)
    with only the Velocities section updated
  - Group assignment file (atom_id group_id) is output separately:
    * Group 0: boundary atoms (≤10 Å from edge) in upper half along axis
    * Group 1: boundary atoms (≤10 Å from edge) in lower half along axis
    * Groups 2-N+1: center atoms in 10 Å radial intervals from axis
        """
    )

    parser.add_argument('input', type=str,
                        help='Input LAMMPS data file path (real units)')
    parser.add_argument('trekis', type=str,
                        help='TREKIS energy deposition file '
                             '(Radial_Track_energy[eV_A^-3].txt)')
    parser.add_argument('output_dir', type=str,
                        help='Output directory path (files will be auto-named)')
    parser.add_argument('--axis', type=str, default='z', choices=['x', 'y', 'z'],
                        help='Central axis for radial distribution (default: z)')
    parser.add_argument('--temp', type=float, default=300.0,
                        help='Initial temperature in K if no velocities '
                             'present (default: 300)')
    parser.add_argument('--time', type=str, default='100.00',
                        help='Time point to use from TREKIS data in fs '
                             '(default: 100.00)')
    parser.add_argument('--density', type=float, default=None,
                        help='Atomic number density in atoms/Å³ '
                             '(default: calculate from structure)')
    parser.add_argument('-k', '--scale', type=float, default=1.0,
                        help='Energy scaling factor (default: 1.0)')
    parser.add_argument('--translate-distance', type=float, default=0.0,
                        help='Rigid-body translation distance in nm applied '
                             'to all atoms before the thermal spike. Atoms '
                             'are wrapped back into the box with periodic '
                             'boundary conditions and image flags reset to 0 '
                             '(default: 0.0, no translation)')
    parser.add_argument('--translate-direction', type=float, nargs=3,
                        default=[1.0, 0.0, 0.0], metavar=('DX', 'DY', 'DZ'),
                        help='Translation direction vector (will be '
                             'normalized). Example: --translate-direction '
                             '1 1 0 (default: 1 0 0)')

    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file not found: {args.input}")
        sys.exit(1)

    trekis_path = Path(args.trekis)
    if not trekis_path.exists():
        print(f"Error: TREKIS file not found: {args.trekis}")
        sys.exit(1)

    try:
        apply_thermal_spike_lammps(
            args.input, args.trekis, args.output_dir,
            axis=args.axis,
            initial_temp=args.temp,
            time_column=args.time,
            atom_density=args.density,
            energy_scale=args.scale,
            translate_distance_nm=args.translate_distance,
            translate_direction=tuple(args.translate_direction))
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
