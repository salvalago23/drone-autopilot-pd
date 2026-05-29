import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

# Class Drone, defines a simulated drone (parameters and dynamics) and
# contains two control loop methods which together become the auto-pilot
class Drone:
    def __init__(self, p0 = np.zeros(6, np.float32)):
        
        self.m = 0.05   # Mass of the rotors
        self.M = 0.07   # Mass of the body
        self.l = 0.25   # Length of the arms
        self.Kw = 10    # Thrust gain
        self.Ktau = 0.02 # Torque gain
        # Inertia matrix
        self.I = np.array([[2 * self.m * self.l**2, 0, 0],
                           [0, 2 * self.m * self.l**2, 0],
                           [0, 0, 4 * self.m * self.l**2]], np.float32)
        # Inverse of the inertia matrix
        self.invI = np.linalg.inv(self.I)

        # Gravity norm
        self.g = 9.8
        # Gravity vector in the inertial reference system
        self.wG = np.array([0, 0, -self.g], np.float32)
        
        # Definition of the state
        # x, y, z coordinates in the world reference system
        # phi, theta, psi Euler angles Rz(ps1)*Ry(theta)*Rx(phi)
        # vx, vy, vz Cartesian velocities w.r.t. the world
        # wx, wy, wz angular velocity in the body reference frame
        self.x = np.array([0, 0, 0,
                           0, 0, 0,
                           0, 0, 0,
                           0, 0, 0], np.float32)
        # Initialise the pose
        self.x[0:6] = p0
        # Equilibrium rotation speed of the rotors
        self.eqw = np.sqrt((self.M + 4 * self.m) * self.g / (4 * self.Kw))
        # What is this for? I don't remember
        self.plotting = False

    # Rotation matrix along the x axis    
    def Rx(self, phi):
        return np.array([[1, 0, 0],
                         [0, np.cos(phi), -np.sin(phi)],
                         [0, np.sin(phi), np.cos(phi)]], np.float32)

    # Rotation matrix along the y axis    
    def Ry(self, theta):
        return np.array([[np.cos(theta), 0, np.sin(theta)],
                         [0, 1, 0],
                         [-np.sin(theta), 0, np.cos(theta)]], np.float32)
                  

    # Rotation matrix along the z axis    
    def Rz(self, psi):
        return np.array([[np.cos(psi), -np.sin(psi), 0],
                         [np.sin(psi), np.cos(psi), 0],
                         [0, 0, 1]], np.float32)
    # Wrong?
    def R(self, psi, theta, phi):
        r11 = np.cos(theta) * np.cos(psi)
        r12 = np.cos(psi) * np.sin(phi) * np.sin(theta) - \
              np.cos(phi) * np.sin(psi)
        r13 = np.sin(phi) * np.sin(psi) + \
              np.cos(phi) * np.cos(psi) * np.sin(theta)
        r21 = np.cos(theta) * np.sin(psi)
        r22 = np.cos(phi) * np.cos(psi) + \
              np.sin(phi) * np.sin(theta) * np.sin(psi)
        r23 = np.cos(phi) * np.sin(theta) * np.sin(psi) - \
              np.cos(psi) * np.sin(phi)
        r31 = -np.sin(theta)
        r32 = np.cos(theta) * np.sin(phi)
        r33 = np.cos(phi) * np.cos(theta)
        return np.array([[r11, r12, r13],
                         [r21, r22, r23],
                         [r31, r32, r33]],np.float32)

    # Obtain the Euler angles from the rotation matrix, not sure if
    # it's correct, but totally unnecessary
    def Euler(self, R):
        psi = np.arctan2(R[1,0],R[0,0])
        phi = np.arctan2(R[2,1],R[2,2])
        theta = np.arcsin(-R[2,0])
        return np.array([phi,theta,psi],np.float32)

    # W matrix to convert time derivatives of the Euler angles into
    # angular velocity vector 
    def W(self, psi, theta, phi):
        return np.array([[np.cos(psi)*np.cos(theta), -np.sin(psi), 0],
                         [np.sin(psi)*np.cos(theta), np.cos(psi), 0],
                         [-np.sin(theta), 0, 1]],np.float32)

    # Inverse of the W matrix, i.e. converts angular velocity vector
    # into time derivatives of the Euler angles
    def invW(self, psi, theta, phi):
        return np.array([[np.cos(psi)/np.cos(theta), np.sin(psi)/np.cos(theta),
                          0],
                         [-np.sin(psi), np.cos(psi), 0],
                         [np.cos(psi)*np.tan(theta), np.sin(psi)*np.tan(theta),
                          1]], np.float32)

    # This function returns the time derivatives of the state
    # variables (x-dot) as a function of the state (x) and the control
    # inputs (angular velocities of the rotors)
    def flow(self, x, W):
        p = x[0:3]   # Position (world)
        eu = x[3:6]  # Euler angles
        v = x[6:9]   # Velocity (world)
        w = x[9:]    # Angular velocity (body)

        debug = False  # print loads of info in case something's going
                       # very wrong

        #Force resulting from the rotors' thrust in the body reference
        # system, i.e. pointing in the z (up) direction
        Fi = self.Kw * np.vstack((np.zeros((2,W.shape[0])), W.T))

        
        if debug:
            print('Flow P: ', x)
            print('Flow Eu: ', eu)
            print('Flow V: ', v)
            print('Flow w: ', w)
            print('Flow U: ', W)
            print('Flow F:\n', Fi)
        
        # Calculate the rotation matrix based on the Euler angles
        R = self.Rz(eu[2]) @ self.Ry(eu[1]) @ self.Rx(eu[0])

        # Calculate the time derivative of the Euler angles based on
        # the angular velocity
        deu = self.invW(eu[2],eu[1],eu[0])@R@w

        # Linear acceleration of the drone
        a = self.wG + 1 / (self.M + 4 * self.m) * np.sum(R@Fi, 1)

        # Reaction torques generated by the rotating blades
        T = self.l * np.sqrt(2) / 2 * np.array([[1,-1,0],
                                                [1,1,0],
                                                [-1,1,0],
                                                [-1,-1,0]]).T
        T = T * np.tile(Fi[2,:],(3,1))
        Tr = self.Ktau * np.vstack((np.zeros((2,W.shape[0])),
                                    np.array([-1, 1, -1, 1],np.float32)*W.T))

        # Cross product by angular velocity as a matrix
        wHat = np.array([[0, -w[2], w[1]],
                         [w[2], 0, -w[0]],
                         [-w[1], w[0], 0]],np.float32)

        # Angular acceleration of the drone
        alpha = self.invI@(np.sum(T + Tr, 1) - wHat@self.I@w)
        
        if debug:
            print('Flow A: ', a)
            print('Flow T: \n', T)
            print('Flow Tsum: \n', np.sum(T,1))
            print('Flow Tr: \n', Tr)
            print('Flow Trsum: \n', np.sum(Tr,1))
            print('Flow Alp', alpha)
            
        # return all the derivatives of the parts of the state
        return np.concatenate((v, deu, a, alpha)) 

    def __call__(self):
        pass

    
    def outer_loop(self, refP, refY):
        # TODO Implement outer loop (step 3)
        Kpx = .25
        #Kdx = .5#sobreamortiguado
        Kpy = .25
        #Kdy = .5#sobreamortiguado

        Kdx = np.sqrt((Kpx*4)/self.g)
        Kdy = np.sqrt((Kpy*4)/self.g)
        Rpxy = self.Rz(self.x[5]).T@self.x[0:3]
        Rvxy = self.Rz(self.x[5]).T@self.x[6:9]

        RrefP = self.Rz(self.x[5]).T@refP

        #print ('rxy: ', Rpxy)
        #print ('rvxy: ', Rvxy)
        #print ('refP: ', RrefP)

        print(self.x[0:3])
        refPitch = Kpx*(RrefP[0] - Rpxy[0]) - Kdx*(Rvxy[0])
        refRoll = -(Kpy*(RrefP[1] - Rpxy[1]) - Kdy*(Rvxy[1]))

        #refPitch = 0
        #refRoll = 0
        
        return refP[2], np.array([refRoll, refPitch, refY],np.float32)
    
    
    def inner_loop(self, refZ, refE):
        # TODO: Implement height and yaw controller (step 1)
        eu = self.x[3:6]  # Euler angles
        w = self.x[9:]
        R = self.Rz(eu[2]) @ self.Ry(eu[1]) @ self.Rx(eu[0])
        deu = self.invW(eu[2],eu[1],eu[0])@R@w

        Kpz = .1
        Kdz = np.sqrt((Kpz*((self.M + 4*self.m)))/self.Kw)
        #Kdz = Kdz/5#para que oscile
        #Kdz =Kdz*5#para sobreamortiguarlo
        #print("Kdz", Kdz)
        KpY = .1
        KdY = np.sqrt((KpY*4*self.m*(self.l**2))/self.Ktau)
        
        t0 = ((self.M + 4*self.m)*self.g)/(4*self.Kw)#self.eqw?
        t = Kpz*(refZ - self.x[2]) - Kdz*(self.x[8])
        y = KpY*(refE[2] - self.x[5]) - KdY*(deu[2])

        # TODO: Implement pitch and roll controller (step 2)
        KpP = .1
        KdP = np.sqrt((KpP*2*self.m*self.l*np.sqrt(2))/self.Kw)
        KpR = .1
        KdR = np.sqrt((KpR*2*self.m*self.l*np.sqrt(2))/self.Kw)

        p = KpP*(refE[1] - self.x[4]) - KdP*(deu[1])
        r = KpR*(refE[0] - self.x[3]) - KdR*(deu[0])

        # TODO: Implement control signal mixing (steps 1 & 2)
        w1 = t0 + t - y + r - p
        w2 = t0 + t + y + r + p
        w3 = t0 + t - y - r + p
        w4 = t0 + t + y - r - p

        return np.array([w1,w2,w3,w4],np.float32)

    # Method to display the drone
    def plot(self):
        if not self.plotting:
            self.fig = plt.figure()
            self.ax = self.fig.add_subplot(projection='3d')
            self.ax.set_xlabel('x')
            self.ax.set_ylabel('y')
            self.ax.set_zlabel('z')
            self.plotting = True
        else:
            self.ax.cla()
        # Scale the size of the axis of the camera reference frame
        self.ax.set_xlim3d(left=-3,right=3)
        self.ax.set_ylim3d(bottom=-3,top=3)
        self.ax.set_zlim3d(bottom=0,top=3.5)
        
        x_lim = self.ax.get_xlim3d()
        y_lim = self.ax.get_ylim3d()
        z_lim = self.ax.get_zlim3d()
        x_rng = abs(x_lim[1] - x_lim[0])
        y_rng = abs(y_lim[1] - y_lim[0])
        z_rng = abs(z_lim[1] - z_lim[0])

        rng = np.array([x_rng, y_rng, z_rng], np.float32)
        c = ['r', 'g', 'b']
        eu = self.x[3:6]  # Euler angles
        R = self.Rz(eu[2]) @ self.Ry(eu[1]) @ self.Rx(eu[0])
        R = R.T
        for ii in range(3):
            E = self.x[0:3] + 0.5 * rng * R[ii,:] / max(rng)
            self.ax.plot3D([self.x[0], E[0]], [self.x[1], E[1]],
                           [self.x[2], E[2]], c=c[ii])
        f = 2*self.l * np.sqrt(2) / 2
        p1 = self.x[0:3] + R.T @ np.array([f,f,0],np.float32)
        p2 = self.x[0:3] + R.T @ np.array([f,-f,0],np.float32)
        p3 = self.x[0:3] + R.T @ np.array([-f,-f,0],np.float32)
        p4 = self.x[0:3] + R.T @ np.array([-f,f,0],np.float32)
        self.ax.plot3D([p1[0],p3[0]],[p1[1],p3[1]],[p1[2],p3[2]],c='k')
        self.ax.plot3D([p2[0],p4[0]],[p2[1],p4[1]],[p2[2],p4[2]],c='k')
        self.ax.set_xlabel('x')
        self.ax.set_ylabel('y')
        self.ax.set_zlabel('z')
        plt.draw()
        plt.pause(0.1)
        #input()
        
        
