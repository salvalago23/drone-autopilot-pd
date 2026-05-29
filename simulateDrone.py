import numpy as np
from drone import Drone

# Definition of the initial state of the drone:
# - Position
# - Euler angles
# - Linear velocity (World reference frame)
# - Angular velocity (Body reference frame)
x0 = np.array([0, # x
               0, # y
               0, # z
               0, # roll (x)
               0, # pitch (y)
               0, # yaw (z)
               0, # vx
               0, # vy
               0, # vz
               0, # wx
               0, # wy
               0], np.float32) # wz
# Create an object of class Drone
d = Drone(x0[0:6])


x = d.x    # Copy of the state 
tf = 15    # Simulation time
dt = 0.01  # Simulation time step
t = 0      # Time variable

count = 0       # Counter to plot every now and then
stepsPlot = 10  # Plot only 1 in stepsPlot simulation steps
refP = np.array([1.2, -2.5, 3.5], np.float32)
#refP = np.array([5, -2, 4.2], np.float32)
refY = np.pi/4

print('Init State')
print('P: ', d.x[0:3])
print('Eu:', d.x[3:6])
print('V: ', d.x[6:9])
print('W: ', d.x[9:])

print('Goal State')
print('P: ', refP)
print('Yaw:', refY)

fd = open('simulation.dat', 'w')

# Loop for tf seconds
while t < tf:
    fd.write(F'{t} {d.x[0]} {d.x[1]} {d.x[2]} ')
    fd.write(F'{d.x[3]} {d.x[4]} {d.x[5]} ')
    fd.write(F'{d.x[6]} {d.x[7]} {d.x[8]} ')
    fd.write(F'{d.x[9]} {d.x[10]} {d.x[11]}\n')
    # Call the outer loop controller with x, y, z and yaw as references
    # the outer loop will return references for z and the Euler angles
    refZ, refE = d.outer_loop(refP, refY)
    # Call the inner loop controller with z and the Euler angles as
    # references, the output will be the square angular velocities of
    # the rotors
    w = d.inner_loop(refZ, refE)
    # Calculate the derivative of the state based on the current state
    # and the angular speeds of the rotors
    dx = d.flow(x, w)
    # Integrate using Euler method
    x = x + dt * dx
    # Increment the time
    t = t + dt
    # set the state in the drone object
    d.x = x
    # Plot if count reached stepsPlot
    if count >= stepsPlot:
        d.plot()
        count = 0
    count += 1

print('Final State')
print('P: ', d.x[0:3])
print('Eu:', d.x[3:6])
print('V: ', d.x[6:9])
print('W: ', d.x[9:])
    
fd.close()

