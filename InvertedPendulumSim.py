import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from matplotlib.widgets import Slider, Button, RadioButtons
from typing import Tuple, Optional
from dataclasses import dataclass

# ============================================================================
# PARAMETERS
# ============================================================================
L = 1.0          # Beam length [m]
W = 0.05         # Beam width [m]
m = 1.0          # Mass [kg]
g = 9.81         # Gravity [m/s²]
c = 0.05         # Viscous damping [N·m·s/rad]
tau_max = 5.0    # Motor torque limit [N·m]
dt = 1/240       # Time step [s]
T = 10.0         # Total duration [s]
SEED = 42        # Random seed for reproducibility

# Default controller gains
DEFAULT_KP = 40.0
DEFAULT_KI = 5.0
DEFAULT_KD = 3.0


@dataclass
class PendulumState:
    """State of the pendulum."""
    theta: float  # Angle [rad], 0 = upright
    omega: float  # Angular velocity [rad/s]


class PendulumPlant:
    """
    Inverted pendulum dynamics for a uniform rod pivoted at one end.
    
    Equation of motion: I·ω̇ = τ - m·g·(L/2)·sin(θ) - c·ω
    where I = (1/3)·m·L² is the moment of inertia about the pivot.
    """
    
    def __init__(self, length: float, mass: float, gravity: float, damping: float):
        self.L = length
        self.m = mass
        self.g = gravity
        self.c = damping
        self.I = (1/3) * mass * length**2  # Inertia about pivot
    
    def derivative(self, state: PendulumState, torque: float) -> Tuple[float, float]:
        """
        Compute state derivatives [θ̇, ω̇].
        
        Args:
            state: Current pendulum state
            torque: Applied motor torque [N·m]
        
        Returns:
            (theta_dot, omega_dot)
        """
        theta_dot = state.omega
        omega_dot = (torque - self.m * self.g * (self.L/2) * np.sin(state.theta) 
                     - self.c * state.omega) / self.I
        return theta_dot, omega_dot
    
    def step_rk4(self, state: PendulumState, torque: float, dt: float) -> PendulumState:
        """
        Integrate dynamics using RK4.
        
        Args:
            state: Current state
            torque: Applied torque [N·m]
            dt: Time step [s]
        
        Returns:
            Next state
        """
        # RK4 integration
        k1_theta, k1_omega = self.derivative(state, torque)
        
        s2 = PendulumState(state.theta + 0.5*dt*k1_theta, 
                          state.omega + 0.5*dt*k1_omega)
        k2_theta, k2_omega = self.derivative(s2, torque)
        
        s3 = PendulumState(state.theta + 0.5*dt*k2_theta,
                          state.omega + 0.5*dt*k2_omega)
        k3_theta, k3_omega = self.derivative(s3, torque)
        
        s4 = PendulumState(state.theta + dt*k3_theta,
                          state.omega + dt*k3_omega)
        k4_theta, k4_omega = self.derivative(s4, torque)
        
        # Combine
        theta_new = state.theta + (dt/6) * (k1_theta + 2*k2_theta + 2*k3_theta + k4_theta)
        omega_new = state.omega + (dt/6) * (k1_omega + 2*k2_omega + 2*k3_omega + k4_omega)
        
        return PendulumState(theta_new, omega_new)


class PIDController:
    """
    PID controller with anti-windup and mode selection.
    
    Output: u = Kp·e + Ki·∫e·dt + Kd·de/dt
    where e = θ_ref - θ (error)
    """
    
    def __init__(self, kp: float, ki: float, kd: float, mode: str = 'PID'):
        self.Kp = kp
        self.Ki = ki
        self.Kd = kd
        self.mode = mode  # 'P', 'PI', or 'PID'
        self.integral = 0.0
        self.prev_error = 0.0
        self.theta_ref = 0.0  # Upright reference
    
    def reset(self):
        """Reset integrator and derivative memory."""
        self.integral = 0.0
        self.prev_error = 0.0
    
    def update_gains(self, kp: float, ki: float, kd: float, mode: str):
        """Update controller parameters."""
        self.Kp = kp
        self.Ki = ki
        self.Kd = kd
        self.mode = mode
    
    def compute(self, theta: float, dt: float) -> float:
        """
        Compute control output.
        
        Args:
            theta: Current angle [rad]
            dt: Time step [s]
        
        Returns:
            Control signal u [N·m] (before saturation)
        """
        error = self.theta_ref - theta
        
        # Proportional term
        u = self.Kp * error
        
        # Integral term (only for PI and PID)
        if self.mode in ['PI', 'PID']:
            self.integral += error * dt
            u += self.Ki * self.integral
        
        # Derivative term (only for PID)
        if self.mode == 'PID':
            derivative = (error - self.prev_error) / dt if dt > 0 else 0.0
            u += self.Kd * derivative
        
        self.prev_error = error
        return u


class Simulator:
    """
    Main simulator managing plant, controller, and visualization.
    """
    
    def __init__(self):
        # Physics
        self.plant = PendulumPlant(L, m, g, c)
        self.controller = PIDController(DEFAULT_KP, DEFAULT_KI, DEFAULT_KD, 'PID')
        
        # State
        self.state: Optional[PendulumState] = None
        self.time = 0.0
        self.paused = False
        
        # History
        self.t_history = []
        self.theta_history = []
        self.tau_history = []
        self.theta0 = 0.0  # Initial angle for metrics
        
        # Random number generator
        self.rng = np.random.default_rng(SEED)
        
        # Initialize state
        self.reset_simulation()
        
        # Setup visualization
        self.setup_figure()
    
    def reset_simulation(self):
        """Reset simulation with random initial condition."""
        # Random initial angle in [-75°, +70°]
        self.theta0 = self.rng.uniform(-75, 75) * np.pi / 180
        self.state = PendulumState(self.theta0, 0.0)
        self.controller.reset()
        self.time = 0.0
        
        # Clear history
        self.t_history = []
        self.theta_history = []
        self.tau_history = []
    
    def compute_metrics(self) -> Tuple[Optional[float], Optional[float], float]:
        """
        Compute rise time, settling time, and overshoot.
        
        Returns:
            (rise_time, settling_time, overshoot_percent)
            None values indicate metric could not be computed.
        """
        if len(self.t_history) < 2:
            return None, None, 0.0
        
        t = np.array(self.t_history)
        theta = np.array(self.theta_history)
        theta_ref = 0.0
        
        # Error magnitude
        error = np.abs(theta - theta_ref)
        A = abs(self.theta0 - theta_ref)
        
        if A < 1e-9:
            return None, None, 0.0
        
        # Rise time: 10% to 90%
        threshold_10 = 0.9 * A  # error drops from A to 0.1*A
        threshold_90 = 0.1 * A
        
        idx_10 = np.where(error <= threshold_10)[0]
        idx_90 = np.where(error <= threshold_90)[0]
        
        rise_time = None
        if len(idx_10) > 0 and len(idx_90) > 0:
            t_10 = t[idx_10[0]]
            t_90 = t[idx_90[0]]
            if t_90 > t_10:
                rise_time = t_90 - t_10
        
        # Settling time: permanently within 2% of A
        settling_time = None
        threshold_settle = 0.02 * A
        
        for i in range(len(error)):
            if np.all(error[i:] <= threshold_settle):
                settling_time = t[i]
                break
        
        # Overshoot
        max_error = np.max(error)
        overshoot = 0.0
        if max_error > A:
            overshoot = 100 * (max_error / A - 1)
        
        return rise_time, settling_time, overshoot
    
    def setup_figure(self):
        """Create figure with animation and controls."""
        self.fig = plt.figure(figsize=(14, 7))
        
        # Left subplot: animation
        self.ax_anim = plt.subplot(1, 2, 1)
        self.ax_anim.set_xlim(-1.25, 1.25)
        self.ax_anim.set_ylim(-1.25, 1.25)
        self.ax_anim.set_aspect('equal')
        self.ax_anim.set_xlabel('x [m]')
        self.ax_anim.set_ylabel('y [m]')
        self.ax_anim.set_title('Inverted Pendulum')
        self.ax_anim.grid(True, alpha=0.3)
        
        # Draw pivot
        pivot = Circle((0, 0), 0.03, color='black', zorder=10)
        self.ax_anim.add_patch(pivot)
        
        # Beam rectangle (will be updated)
        # Position rectangle so it extends from (0, -W/2) to (L, W/2)
        import matplotlib.transforms as transforms
        self.beam = Rectangle((0, -W/2), L, W, angle=0, 
                              color='steelblue', zorder=5)
        # Create transformation that will rotate around (0, 0)
        self.t_start = self.ax_anim.transData
        self.beam.set_transform(self.t_start)
        self.ax_anim.add_patch(self.beam)
        
        # Right subplot: time plot
        self.ax_time = plt.subplot(1, 2, 2)
        self.ax_time.set_xlabel('Time [s]')
        self.ax_time.set_ylabel('θ [rad]', color='blue')
        self.ax_time.tick_params(axis='y', labelcolor='blue')
        self.ax_time.grid(True, alpha=0.3)
        
        self.ax_tau = self.ax_time.twinx()
        self.ax_tau.set_ylabel('τ [N·m] Motor Torque', color='red')
        self.ax_tau.tick_params(axis='y', labelcolor='red')
        
        self.line_theta, = self.ax_time.plot([], [], 'b-', label='θ(t)', linewidth=1.5)
        self.line_tau, = self.ax_tau.plot([], [], 'r-', label='τ(t)', linewidth=1.5, alpha=0.7)
        self.line_ref = self.ax_time.axhline(0, color='green', linestyle='--', 
                                             linewidth=1, alpha=0.5, label='θ_ref')
        
        # Metric lines (initially invisible)
        self.line_tr = self.ax_time.axvline(0, color='purple', linestyle='--', 
                                            linewidth=1, alpha=0, label='Rise Time')
        self.line_ts = self.ax_time.axvline(0, color='orange', linestyle='--',
                                            linewidth=1, alpha=0, label='Settling Time')
        
        # Text box for metrics
        self.metric_text = self.ax_time.text(0.98, 0.02, '', transform=self.ax_time.transAxes,
                                             fontsize=9, verticalalignment='bottom',
                                             horizontalalignment='right',
                                             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
        
        # Create control widgets
        plt.subplots_adjust(bottom=0.35, left=0.08, right=0.92)
        
        # Sliders
        ax_kp = plt.axes([0.15, 0.25, 0.3, 0.02])
        ax_ki = plt.axes([0.15, 0.20, 0.3, 0.02])
        ax_kd = plt.axes([0.15, 0.15, 0.3, 0.02])
        
        self.slider_kp = Slider(ax_kp, 'Kp', 0, 200, valinit=DEFAULT_KP, valstep=0.5)
        self.slider_ki = Slider(ax_ki, 'Ki', 0, 50, valinit=DEFAULT_KI, valstep=0.1)
        self.slider_kd = Slider(ax_kd, 'Kd', 0, 20, valinit=DEFAULT_KD, valstep=0.1)
        
        # Radio buttons for controller mode
        ax_radio = plt.axes([0.15, 0.05, 0.1, 0.08])
        self.radio = RadioButtons(ax_radio, ('P', 'PI', 'PID'), active=2)
        
        # Buttons
        ax_reseed = plt.axes([0.55, 0.15, 0.1, 0.04])
        ax_pause = plt.axes([0.55, 0.09, 0.1, 0.04])
        
        self.btn_reseed = Button(ax_reseed, 'Reseed')
        self.btn_pause = Button(ax_pause, 'Pause')
        
        # Connect callbacks
        self.slider_kp.on_changed(self.on_slider_change)
        self.slider_ki.on_changed(self.on_slider_change)
        self.slider_kd.on_changed(self.on_slider_change)
        self.radio.on_clicked(self.on_mode_change)
        self.btn_reseed.on_clicked(self.on_reseed)
        self.btn_pause.on_clicked(self.on_pause)
        
        # Animation timer
        self.timer = self.fig.canvas.new_timer(interval=int(dt * 1000))
        self.timer.add_callback(self.animate_step)
        self.timer.start()
    
    def on_slider_change(self, val):
        """Handle slider changes."""
        kp = self.slider_kp.val
        ki = self.slider_ki.val
        kd = self.slider_kd.val
        mode = self.radio.value_selected
        self.controller.update_gains(kp, ki, kd, mode)
        self.reset_simulation()
    
    def on_mode_change(self, label):
        """Handle controller mode change."""
        kp = self.slider_kp.val
        ki = self.slider_ki.val
        kd = self.slider_kd.val
        self.controller.update_gains(kp, ki, kd, label)
        self.reset_simulation()
    
    def on_reseed(self, event):
        """Handle reseed button click."""
        self.reset_simulation()
    
    def on_pause(self, event):
        """Handle pause/resume button click."""
        self.paused = not self.paused
        self.btn_pause.label.set_text('Resume' if self.paused else 'Pause')
    
    def animate_step(self):
        """Advance simulation and update visualization."""
        if self.paused or self.time >= T:
            return
        
        # Compute control
        u = self.controller.compute(self.state.theta, dt)
        tau = np.clip(u, -tau_max, tau_max)
        
        # Step physics
        self.state = self.plant.step_rk4(self.state, tau, dt)
        self.time += dt
        
        # Record history
        self.t_history.append(self.time)
        self.theta_history.append(self.state.theta)
        self.tau_history.append(tau)
        
        # Update visualization every few steps
        if len(self.t_history) % 4 == 0:
            self.update_plots()
    
    def update_plots(self):
        """Update animation and time plots."""
        # Update beam position
        # Use transformation to rotate rectangle around pivot point (0, 0)
        import matplotlib.transforms as transforms
        theta_rad = self.state.theta + np.pi/2  # Add 90° to make upright = vertical
        
        # Create a rotation transform around (0, 0)
        t = transforms.Affine2D().rotate_around(0, 0, theta_rad) + self.ax_anim.transData
        self.beam.set_transform(t)
        
        # Update time plots
        if len(self.t_history) > 0:
            self.line_theta.set_data(self.t_history, self.theta_history)
            self.line_tau.set_data(self.t_history, self.tau_history)
            
            # Auto-scale axes
            self.ax_time.relim()
            self.ax_time.autoscale_view()
            self.ax_tau.relim()
            self.ax_tau.autoscale_view()
            
            # Compute and display metrics
            rise_time, settling_time, overshoot = self.compute_metrics()
            
            # Update metric lines
            if rise_time is not None:
                # Show rise time at t_10
                t_10 = None
                A = abs(self.theta0)
                threshold_10 = 0.9 * A
                error = np.abs(np.array(self.theta_history))
                idx_10 = np.where(error <= threshold_10)[0]
                if len(idx_10) > 0:
                    t_10 = self.t_history[idx_10[0]]
                    self.line_tr.set_xdata([t_10, t_10])
                    self.line_tr.set_alpha(0.5)
            else:
                self.line_tr.set_alpha(0)
            
            if settling_time is not None:
                self.line_ts.set_xdata([settling_time, settling_time])
                self.line_ts.set_alpha(0.5)
            else:
                self.line_ts.set_alpha(0)
            
            # Format metric text
            tr_str = f"{rise_time:.3g}" if rise_time is not None else "—"
            ts_str = f"{settling_time:.3g}" if settling_time is not None else "—"
            os_str = f"{overshoot:.3g}"
            
            metric_str = f"Rise Time: {tr_str} s\nSettling Time: {ts_str} s\nOvershoot: {os_str}%"
            self.metric_text.set_text(metric_str)
        
        self.fig.canvas.draw_idle()
    
    def run(self):
        """Start the simulation."""
        plt.show()


# ============================================================================
# MAIN
# ============================================================================
if __name__ == '__main__':
    sim = Simulator()
    sim.run()