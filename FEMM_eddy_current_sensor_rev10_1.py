import femm
import time
import json
import os

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.cm as cm
from matplotlib import colormaps
import matplotlib.colors as colors
from matplotlib.ticker import (MultipleLocator, AutoMinorLocator)

import multiprocessing as mp
import math as m
import numpy as np
from scipy.optimize._differentialevolution import DifferentialEvolutionSolver


PLOT_X = 0   # index of parameter to plot on X-axis
PLOT_Y = 1   # index of parameter to plot on Y-axis

script_path = Path(__file__).resolve()
script_dir = script_path.parent

# *********************************************************************
# Input parameters of eddy current sensor
# *********************************************************************

param = {
    'author':'MP',
    'start_time': '',
    'execution_time': '',
    'coil_type': 'coil',            # 'single_round' = single wire solid round conductor, 'coil' = coil (multiple conductors)
    'coil_n': 100,                  # Applies only, if coil_type == 'coil': number of turns (sensing coil)
    'coil_dia': 20,                 # Applies only, if coil_type == 'single_round': in mm (diameter of single wire loop) 
    'coil_inner_dia': 30,           # Applies only, if coil_type == 'coil': in mm (inner diameter of sensing coil)
    'coil_outer_dia': 40,           # Applies only, if coil_type == 'coil': in mm (outer diameter of sensing coil)
    'coil_h': 5,                    # Applies only, if coil_type == 'coil': in mm (height of sensing coil)
    'coil_wire_dia': 0.5,           # Applies only, if coil_type == 'coil': in mm (diameter of wire used for sensing coil)
    'coil_wire_typ': 3,             # Applies only, if coil_type == 'coil': not laminated (=0), magnet wire (=3), stranded (=4), litz wire (=5)
    'coil_freq': 10000,             # in Hz
    'coil_current': 1,              # in A
    'coil_mat_cond': 58,            # in MS/m (conductivity of the coil material)
    'coil_mat_rel_perm': 1,         # no unit (relative permeability of the coil material)
    'coil_mesh_size': 0.5,            # in mm (mesh size of the coil)
    'target_inner_dia': 0,          # in mm (inner diameter of target)
    'target_outer_dia': 20,         # in mm (outer diameter of target)
    'target_pos': 0,                # in mm (distance between coil and target)
    'target_h': 1,                  # in mm (height of target)
    'target_mat_cond': 35,          # in MS/m (conductivity of the target material)
    'target_mat_rel_perm': 1,       # not unit (relative permeability of the target material)
    'target_mesh_size': 0.2,        # in mm (mesh size of the target)
    'mesh_refine_active': 1,        # if =1, the refined mesh area is active, if =0 it is inactive
    'mesh_refine_size': 1,          # in mm (mesh size of the refined mesh area)
    'mesh_refine_spacing': 5,       # in mm (defines the distance from the target and coil)
    'boundary_r': 100,              # radius of the boundary
    'boundary_n': 6,                # number of sheels to be used
    'boundary_bc': 0,               # Dirichlet (=0), Neumann (=1)
    'coil_L': 0,                    # in Henry (inductance of the coil)
    'coil_L_far': 0,                # in Henry (inductance of the coil)
    'coil_L_near': 0,               # in Henry (inductance of the coil)
    'coil_dL_per': 0,               # % change of coil inductance
    'coil_R': 0,                    # in Ohm (resistance of the coil)
    'coil_R_far': 0,                # in Ohm (resistance of the coil)
    'coil_R_near': 0,               # in Ohm (resistance of the coil)
    'coil_dR_per': 0,               # % change of coil resistance
    'goal': 0,                      # Only used for optimization
    'path_file_output': str(script_dir),
    'femm_file': str(script_dir)+'/temp.fem',
    'number_of_runs': 0
}


class DebugCallback:
    def __init__(self):
        self.generation = 0
        self.solver = None

        self.cmap = colormaps.get_cmap("tab20")
        self.norm = colors.Normalize(vmin=0, vmax=20)

    def __call__(self, xk, convergence):
        global fig_population, ax_population, ax_bestL, best_L_percent_history

        print("Callback generation:", self.generation)

        pop_real = self.solver._scale_parameters(self.solver.population)

        xs = pop_real[:, 0]
        ys = pop_real[:, 1]

        color = self.cmap(self.norm(self.generation))
        label = f"Gen {self.generation}"

        # --- Scatter plot ---
        ax_population.scatter(xs, ys, s=30, alpha=0.7, color=color, label=label)

        # Update legend properly
        handles, labels = ax_population.get_legend_handles_labels()
        ax_population.legend(handles, labels, loc="upper right", fontsize=6)

        # --- Best L% plot ---
        best_L = param['coil_dL_per']
        best_L_percent_history.append(best_L)

        gens = list(range(len(best_L_percent_history)))
        ax_bestL.plot(gens, best_L_percent_history, color="blue", marker="o")

        fig_population.canvas.draw()
        fig_population.canvas.flush_events()

        plt.pause(0.01)

        self.generation += 1




def eddy_current_sensor_femm(p):
    
    # Get start time
    p['start_time'] = time.asctime()
    temp_start_time = time.time()

    # Parameter (hidden=1)
    femm.openfemm(1);

    # Magnetics Problem
    femm.newdocument(0);

    # Define problem type
    femm.mi_probdef(p['coil_freq'], "millimeters", "axi", 1.e-8, 0, 30, 1)

    # Draw sensing coil
    if  p['coil_type'] == 'single_round':
        femm.mi_drawarc(p['coil_dia']/2,-p['coil_wire_dia']/2,p['coil_dia']/2,p['coil_wire_dia']/2,180,1)
        femm.mi_drawarc(p['coil_dia']/2,p['coil_wire_dia']/2,p['coil_dia']/2,-p['coil_wire_dia']/2,180,1)
    
    if  p['coil_type'] == 'coil':
        femm.mi_drawrectangle(p['coil_inner_dia']/2, p['coil_h']/2, p['coil_outer_dia']/2, -p['coil_h']/2)

    # Draw refined air region
    if p['mesh_refine_active'] == 1:

        # Vertical bounds of coil
        coil_top =  p['coil_h']/2
        coil_bottom = -p['coil_h']/2

        # Vertical bounds of target (target_pos may be negative)
        target_top = p['target_pos']+p['target_h']/2
        target_bottom = p['target_pos']-p['target_h']/2

        # Combined vertical region with spacing
        y_min = min(coil_bottom, target_bottom)-p['mesh_refine_spacing']
        y_max = max(coil_top, target_top)+p['mesh_refine_spacing']

        # Horizontal region with spacing
        x_max = max(p['coil_outer_dia'], p['target_outer_dia'])/2+p['mesh_refine_spacing']

        # Draw refined air region
        femm.mi_drawrectangle(0, y_min, x_max, y_max)

        
    # Draw target
    femm.mi_drawrectangle(p['target_inner_dia']/2, p['target_pos']-p['target_h']/2, p['target_outer_dia']/2, p['target_pos']+p['target_h']/2)

    # Define an "open" boundary condition using the built-in function
    femm.mi_makeABC(p['boundary_n'], p['boundary_r'], 0, 0, p['boundary_bc'])

    # Add some block labels materials properties

    ##    mi_addmaterial(’matname’, mu x, mu y, H c, J, Cduct, Lam d, Phi hmax, lam fill, LamType, Phi
    ##    hx, Phi hy, nstr, dwire) adds a new material with called ’matname’ with the material properties:
    ##    mu x Relative permeability in the x- or r-direction.
    ##    – mu y Relative permeability in the y- or z-direction.
    ##    – H c Permanent magnet coercivity in Amps/Meter.
    ##    – J Applied source current density in Amps/mm2.
    ##    – Cduct Electrical conductivity of the material in MS/m.
    ##    – Lam d Lamination thickness in millimeters.
    ##    – Phi hmax Hysteresis lag angle in degrees, used for nonlinear BH curves.
    ##    – Lam fill Fraction of the volume occupied per lamination that is actually filled with iron (Note
    ##    that this parameter defaults to 1 in the femm preprocessor dialog box because, by default,
    ##    iron completely fills the volume)
    ##    – Lamtype Set to
    ##    ∗ 0 – Not laminated or laminated in plane
    ##    ∗ 1 – laminated x or r
    ##    ∗ 2 – laminated y or z
    ##    ∗ 3 – magnet wire
    ##    ∗ 4 – plain stranded wire
    ##    ∗ 5 – Litz wire
    ##    ∗ 6 – square wire
    ##    – Phi hx Hysteresis lag in degrees in the x-direction for linear problems.
    ##    – Phi hy Hysteresis lag in degrees in the y-direction for linear problems.
    ##    – nstr Number of strands in the wire build. Should be 1 for Magnet or Square wire.
    ##    – dwire Diameter of each of the wire’s constituent strand in millimeters
        
    femm.mi_addmaterial('air', 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0)

    if  p['coil_type'] == 'coil':
        femm.mi_addmaterial('coil_mat', p['coil_mat_rel_perm'], p['coil_mat_rel_perm'], 0, 0, p['coil_mat_cond'], 0, 0, 1, p['coil_wire_typ'], 0, 0, 1, p['coil_wire_dia'])

    if  p['coil_type'] == 'single_round':
        femm.mi_addmaterial('coil_mat', p['coil_mat_rel_perm'], p['coil_mat_rel_perm'], 0, 0, p['coil_mat_cond'], 0, 0, 0, 0, 0, 0, 0, 0)

    
    femm.mi_addmaterial('target_mat', p['target_mat_rel_perm'], p['target_mat_rel_perm'], 0, 0, p['target_mat_cond'], 0, 0, 0, 0, 0, 0, 0, 0)

    # Add circuit properties
    # mi_addcircprop(’circuitname’, i, circuittype) adds a new circuit property with name
    # ’circuitname’ with a prescribed current. The circuittype parameter is 0 for a parallel-
    # connected circuit and 1 for a series-connected circuit.
    femm.mi_addcircprop('coil', p['coil_current'], 1)

    # Add block labels, one to each: Core, coils, and air regions

    # Sensing coil
    if  p['coil_type'] == 'coil':
        femm.mi_addblocklabel(p['coil_inner_dia']/2+(p['coil_outer_dia']-p['coil_inner_dia'])/4, 0) 
        femm.mi_selectlabel(p['coil_inner_dia']/2+(p['coil_outer_dia']-p['coil_inner_dia'])/4, 0)
        femm.mi_setblockprop('coil_mat', 0, p['coil_mesh_size'], 'coil', 0, 0, p['coil_n'])
        femm.mi_clearselected()

    if  p['coil_type'] == 'single_round':
        femm.mi_addblocklabel(p['coil_dia']/2, 0)
        femm.mi_selectlabel(p['coil_dia']/2, 0)
        femm.mi_setblockprop('coil_mat', 0, p['coil_mesh_size'], 'coil', 0, 0, 1)
        femm.mi_clearselected()
    
    # Target
    femm.mi_addblocklabel(p['target_inner_dia']/2+(p['target_outer_dia']-p['target_inner_dia'])/4, p['target_pos'])
    femm.mi_selectlabel(p['target_inner_dia']/2+(p['target_outer_dia']-p['target_inner_dia'])/4, p['target_pos'])
    femm.mi_setblockprop('target_mat', 0, p['target_mesh_size'], 0, 0, 0, 0)
    femm.mi_clearselected()

    # Air region
    femm.mi_addblocklabel(0.8*p['boundary_r'], 0) 
    femm.mi_selectlabel(0.8*p['boundary_r'], 0)
    femm.mi_setblockprop('air', 1, 0, '<None>', 0, 0, 0)
    femm.mi_clearselected()

    # Refined mesh area (includes target and coil)
    if  p['mesh_refine_active'] == 1:
        if p['coil_outer_dia'] > p['target_outer_dia']:
            max_outer_dia = p['coil_outer_dia']
        else:
            max_outer_dia = p['target_outer_dia']        
        femm.mi_addblocklabel(0.5*p['mesh_refine_spacing']+max_outer_dia/2, 0)
        femm.mi_selectlabel(0.5*p['mesh_refine_spacing']+max_outer_dia/2, 0)
        femm.mi_setblockprop('air', 0, p['mesh_refine_size'], '<None>', 0, 0, 0)
        femm.mi_clearselected()

    # Now, the finished input geometry can be displayed.
    femm.mi_zoomnatural()

    # We have to give the geometry a name before we can analyze it.
    femm.mi_saveas(p['femm_file'])

    # Now,analyze the problem and load the solution when the analysis is finished
    femm.mi_analyze()
    femm.mi_loadsolution()

    sensing_coil_properties = femm.mo_getcircuitproperties('coil')
    sensing_coil_impedance = sensing_coil_properties[1]/sensing_coil_properties[0]

    #print(sensing_coil_impedance)

    p['coil_R'] = sensing_coil_impedance.real
    p['coil_L'] = (sensing_coil_impedance.imag)/(2*m.pi*p['coil_freq'])

    # Close FEMM window
    femm.closefemm()

    # Stop time
    p['execution_time'] = "{:.2f}".format(time.time()-temp_start_time)
    return sensing_coil_properties



def createTable(name_x, name_y, name_z, x, y, z):
    output_str = ""
    header_x = ".PARAM "+str(name_z)+"=table("+str(name_x)+","
    header_y = "table("+str(name_y)

    output_str += header_x

    x_i = 0

    for x_val in x:
        y_i = 0
        temp_str = ""
        temp_str += header_y
    
        for y_val in y:
            temp_str = temp_str+", "+str(y[y_i])
            temp_str = temp_str+", "+str(z[x_i, y_i])
            y_i += 1
            
        temp_str += ")"

        output_str = output_str+"\n"+"+ "
        output_str = output_str+str(x[x_i])+", "

        output_str += temp_str

        if (x_i != (len(x)-1)):
            output_str += ","

        x_i += 1

    output_str += ")\n"

    return output_str



def createSPICEmodel(results, file_output):
    subcircuit_name = "LOSSY_INDUCTOR"
    freq = results[0]
    target_pos = results[1]
    res = results[2]
    ind = results[3]*(1e-6)
    name_x = "FREQ"
    name_y = "POS"
    
    header_subcircuit = ".SUBCKT "+subcircuit_name+" LP LN PARAMS: "+name_x+"="+str(min(freq))+" "+name_y+"="+str(min(target_pos))+"\n"
    end_subcircuit = ".ENDS "+subcircuit_name+"\n"
    
    with open(file_output, "w") as f:
        
        # Notes
        f.write("**********************************************************\n")
        f.write("* FEMM4.2 based lossy inductor model\n")
        f.write("* Date: "+time.asctime()+"\n")
        f.write("* Author: "+param['author']+"\n")
        f.write("* Frequency range: "+str(min(freq))+" - "+str(max(freq))+" Hz\n")
        f.write("* Position range: "+str(min(target_pos))+" - "+str(max(target_pos))+" mm\n")
        f.write("**********************************************************\n")
        f.write("\n")

        # SUBCIRCUIT
        f.write(header_subcircuit)
        f.write("\n")
        f.write(createTable(name_x, name_y, "RES", freq, target_pos, res))
        f.write("\n")
        f.write(createTable(name_x, name_y, "IND", freq, target_pos, ind))
        f.write("\n")
        f.write("R1 LP 2 {RES}\n")
        f.write("L1 2 LN {IND}\n")
        f.write(end_subcircuit)


def iterateOverFreqAndPos(pos_min, pos_max, pos_pts, freq_min, freq_max, freq_pts):
    target_pos = np.linspace(pos_min, pos_max, pos_pts, endpoint=True)
    freq = np.linspace(freq_min, freq_max, freq_pts, endpoint=True)

    res = np.zeros((len(freq), len(target_pos)))
    ind = np.zeros((len(freq), len(target_pos)))
    
    pos_index = 0

    for i_pos in target_pos:
        freq_index = 0
        for i_freq in freq:
            param['target_pos'] = i_pos
            param['coil_freq'] = i_freq
            eddy_current_sensor_femm(param)
            res[freq_index, pos_index] = param['coil_R'] 
            ind[freq_index, pos_index] = param['coil_L']
            print(json.dumps(param, indent=4))
            freq_index += 1  
        pos_index += 1

    return freq, target_pos, res, ind


def plotLossyInductorAtSingleFreq(pos_min, pos_max, pos_pts):

    target_pos = np.linspace(pos_min, pos_max, pos_pts, endpoint=True)

    inductance_list = []
    resistance_list = []

    # Sweep over target positions
    for pos in target_pos:
        param['target_pos'] = pos
        eddy_current_sensor_femm(param)

        inductance_list.append(1e6 * param['coil_L'])   # µH
        resistance_list.append(param['coil_R'])

        print(json.dumps(param, indent=4))

    # Create plot
    fig, ax1 = plt.subplots()
    ax1.set_xlabel('Target pos [mm]')
    ax1.set_ylabel('Inductance [uH]', color='tab:red')

    # Inductance curve
    ax1.plot(target_pos, inductance_list, color='tab:red', linewidth=1.5)
    ax1.tick_params(axis='y', labelcolor='tab:red')

    # Resistance curve on second axis
    ax2 = ax1.twinx()
    ax2.set_ylabel('Resistance [Ohm]', color='tab:blue')
    ax2.plot(target_pos, resistance_list, color='tab:blue', linestyle='--', linewidth=1.5)
    ax2.tick_params(axis='y', labelcolor='tab:blue')

    # Parameter box
    bbox = dict(boxstyle='round', fc='blanchedalmond', ec='orange', alpha=0.5)

    temp_p = param.copy()
    temp_p.pop('femm_file', None)
    temp_p.pop('path_file_output', None)

    ax1.grid()
    ax1.text(
        0.95, 0.75,
        json.dumps(temp_p, indent=4),
        fontsize=4,
        bbox=bbox,
        horizontalalignment='right',
        verticalalignment='top',
        transform=ax1.transAxes
    )

    fig.tight_layout()
    plt.show()



def plotLossyInductorAtMultipleFreq(pos_min, pos_max, pos_pts, freq_min, freq_max, freq_pts):

    # Run the sweep
    freq, target_pos, res_matrix, ind_matrix = iterateOverFreqAndPos(pos_min, pos_max, pos_pts,freq_min, freq_max, freq_pts)

    # Convert inductance to µH
    ind_matrix_uH = 1e6 * ind_matrix

    # Create plot
    fig, ax1 = plt.subplots()
    ax1.set_xlabel('Target pos [mm]')
    ax1.set_ylabel('Inductance [uH]', color='tab:red')

    # Plot inductance curves for each frequency
    for i, f in enumerate(freq):
        ax1.plot(target_pos, ind_matrix_uH[i, :], label=f"{f:.0f} Hz", linewidth=1)
    ax1.tick_params(axis='y', labelcolor='tab:red')

    # Second axis for resistance
    ax2 = ax1.twinx()
    ax2.set_ylabel('Resistance [Ohm]', color='tab:blue')

    # Plot resistance curves
    for i, f in enumerate(freq):
        ax2.plot(target_pos, res_matrix[i, :], linestyle='--', linewidth=1)
    ax2.tick_params(axis='y', labelcolor='tab:blue')

    # Add legends
    ax1.legend(title="Frequency", loc="upper left")

    # Parameter box
    bbox = dict(boxstyle='round', fc='blanchedalmond', ec='orange', alpha=0.5)
    temp_p = param.copy()
    temp_p.pop('femm_file', None)
    temp_p.pop('path_file_output', None)

    ax1.grid()
    ax1.text(0.95, 0.75, json.dumps(temp_p, indent=4),
             fontsize=4, bbox=bbox,
             horizontalalignment='right',
             verticalalignment='top',
             transform=ax1.transAxes)

    fig.tight_layout()
    plt.show()

    return freq, target_pos, res_matrix, ind_matrix_uH


def objective(values):

    coil_outer_dia = values[0]
    coil_inner_dia = values[1]
    param['coil_freq'] = values[2]
    param['coil_height'] = values[3]
    coil_h = param['coil_h']

    # Geometry checks
    if coil_inner_dia >= coil_outer_dia:
        return 999999

    if (coil_h < param['coil_wire_dia']) or (((coil_outer_dia-coil_inner_dia)/2) < param['coil_wire_dia']):
        return 999999

    # Compute turns
    h_turns = int(((coil_outer_dia-coil_inner_dia)/2) / param['coil_wire_dia'])
    d_turns = int(coil_h / param['coil_wire_dia'])
    max_turns = h_turns * d_turns

    # Update coil geometry
    param['coil_n'] = max_turns
    param['coil_outer_dia'] = coil_outer_dia
    param['coil_inner_dia'] = coil_inner_dia
    param['coil_h'] = coil_h

    # Save original conductivity
    original_cond = param['target_mat_cond']

    # Run FEMM with conductive target
    eddy_current_sensor_femm(param)
    L_near = param['coil_L']
    R_near = param['coil_R']

    # Run FEMM with non-conductive target
    param['target_mat_cond'] = 0
    eddy_current_sensor_femm(param)
    L_far = param['coil_L']
    R_far = param['coil_R']

    # Restore original conductivity
    param['target_mat_cond'] = original_cond

    # Avoid division by zero
    if L_far == 0:
        return 999999

    L_percent = abs(100 * (L_far - L_near) / L_far)
    R_percent = abs(100 * (R_far - R_near) / R_far)

    goal = -L_percent

    # Logging
    param['goal'] = goal
    param['coil_L_near'] = L_near
    param['coil_L_far'] = L_far
    param['coil_R_near'] = R_near
    param['coil_R_far'] = R_far
    param['coil_dL_per'] = L_percent
    param['coil_dR_per'] = R_percent

    with open(param['path_file_output'] + "raw_output.txt", 'a') as f:
        if param['number_of_runs'] == 0:
            f.write('\t'.join(param.keys()) + '\n')
        f.write('\t'.join(str(param[k]).replace('.', ',') for k in param) + '\n')

    param['number_of_runs'] += 1

    print("Objective called with:", values)

    return goal


def optimizer():
    global fig_population, ax_population, ax_bestL, best_L_percent_history

    best_L_percent_history = []   # reset history at start

    min_coil_outer_dia = 36
    max_coil_outer_dia = 60

    min_coil_inner_dia = 35
    max_coil_inner_dia = 50

    min_freq = 2000
    max_freq = 100000

    min_coil_height = 4
    max_coil_height = 10

    plt.ion()

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(8, 10), sharex=False
    )

    # --- Subplot 1: Population scatter ---
    ax1.set_xlabel("Coil Outer Diameter [mm]")
    ax1.set_ylabel("Coil Inner Diameter [mm]")
    ax1.set_title("Population per Generation")
    ax1.grid(True)

    # --- Subplot 2: Best L_percent ---
    ax2.set_xlabel("Generation")
    ax2.set_ylabel("Best L_percent [%]")
    ax2.set_title("Best L_percent Over Generations")
    ax2.grid(True)

    # Store globally so callback can use them
    fig_population = fig
    ax_population = ax1
    ax_bestL = ax2

    fig.subplots_adjust(hspace=0.35)


    # --- Optimization bounds ---
    bounds = [
        (min_coil_outer_dia, max_coil_outer_dia),
        (min_coil_inner_dia, max_coil_inner_dia),
        (min_freq, max_freq),
        (min_coil_height, max_coil_height)
    ]

    # --- Create callback ---
    cb = DebugCallback()

    # --- Create solver manually (correct way to access population) ---
    solver = DifferentialEvolutionSolver(
        objective,
        bounds,
        maxiter=20,
        popsize=8,
        polish=False,
        updating='immediate',
        callback=cb
    )


    # Attach solver to callback
    cb.solver = solver

    # --- Run optimization ---
    result = solver.solve()   # <-- no callback argument here

    print("Optimization finished.")
    print("Best parameters:", result.x)
    print("Best L_percent:", best_L_percent_history[-1])



def sim():
    print("Simulation started ...")
    #results = differential_evolution(objective, bounds, args=(), maxiter=10, popsize=100)
    #plotLossyInductorAtMultipleFreq(-20, 20, 11, 50000, 200000, 5)
    #plotLossyInductorAtSingleFreq(-20, 20, 21)

    results = plotLossyInductorAtMultipleFreq(0, 40, 41, 10000, 100000, 2)
    createSPICEmodel(results, str(script_dir)+'/LOSSY_INDUCTOR.txt')


if __name__ == "__main__":
    sim()

