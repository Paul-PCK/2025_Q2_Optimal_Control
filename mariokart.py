import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

# ============================================================
# Helper math functions
# ============================================================

def angle_wrap(th):
    # wrap angle to [-pi, pi]
    th_wrapped = (th + np.pi) % (2*np.pi) - np.pi
    return th_wrapped

def poly3_eval(coef, x, x0):
    # coef: [c1, c2, c3, c4] for y = c1 + c2*(x-x0) + c3*(x-x0)^2 + c4*(x-x0)^3
    dx = (x - x0)
    return coef[0] + coef[1]*dx + coef[2]*dx**2 + coef[3]*dx**3

def splineinter(xa, ya, da, xb, yb, db):
    """
    Hermite-like cubic between (xa,ya) and (xb,yb),
    with slope da at xa and slope db at xb.
    We solve for coefficients c1..c4 of:
    y(x) = c1 + c2*(x-xa) + c3*(x-xa)^2 + c4*(x-xa)^3
    """
    dx = xb - xa

    # boundary conditions
    # yb = ya + da*dx + c3*dx^2 + c4*dx^3
    # db = da + 2*c3*dx + 3*c4*dx^2
    A = np.array([[dx**2,     dx**3],
                  [2*dx,  3*dx**2]], dtype=float)
    b = np.array([
        yb - ya - da*dx,
        db - da
    ], dtype=float)

    if abs(np.linalg.det(A)) < 1e-12:
        # fallback: if dx == 0 or degenerate, just do linear
        c3 = 0.0
        c4 = 0.0
    else:
        c3, c4 = np.linalg.solve(A, b)

    c1 = ya
    c2 = da
    return np.array([c1, c2, c3, c4], dtype=float)

def arclength_param(pts):
    """
    pts: Nx2 array
    returns:
      s_norm: normalized arclength in [0,1]
      xs, ys: arrays of same length
    Ensures closure.
    """
    pts = np.array(pts, dtype=float)

    # remove consecutive duplicates
    diffs = np.vstack(([0,0], np.diff(pts, axis=0)))
    keep = np.linalg.norm(diffs, axis=1) > 1e-9
    keep[0] = True
    pts = pts[keep]

    xs = pts[:,0].copy()
    ys = pts[:,1].copy()

    # close loop if not already
    if (xs[-1] != xs[0]) or (ys[-1] != ys[0]):
        xs = np.append(xs, xs[0])
        ys = np.append(ys, ys[0])

    seg = np.sqrt(np.diff(xs)**2 + np.diff(ys)**2)
    s = np.concatenate(([0.0], np.cumsum(seg)))
    s_norm = s / s[-1]
    return s_norm, xs, ys

def interp_track(sq, s_dist, waypts):
    """
    Interpolate along centerline by arc-length distance sq with wrap.
    s_dist: array of cumulative arc lengths
    waypts: Nx2 array of centerline points
    """
    track_length_local = s_dist[-1]

    # wrap sq
    while sq < 0:
        sq += track_length_local
    while sq > track_length_local:
        sq -= track_length_local

    # find segment where s_dist[i] <= sq < s_dist[i+1]
    idx = np.searchsorted(s_dist, sq, side='right') - 1
    if idx < 0:
        idx = 0
    if idx >= len(s_dist)-1:
        idx = len(s_dist)-2

    s0 = s_dist[idx]
    s1 = s_dist[idx+1]
    p0 = waypts[idx,:]
    p1 = waypts[idx+1,:]

    if s1 > s0:
        alpha = (sq - s0) / (s1 - s0)
    else:
        alpha = 0.0

    p = (1-alpha)*p0 + alpha*p1
    return p  # (2,)

def project_to_track(p, s_dist, waypts):
    """
    Project arbitrary point p=[x,y] onto the centerline polyline (waypts).
    Returns:
      s_hat: arc-length location of closest point
      p_hat: coordinates of closest point
    """
    p = np.array(p, dtype=float)
    best_d2 = np.inf
    best_s = 0.0
    best_pt = waypts[0,:]

    for k in range(len(waypts)-1):
        p0 = waypts[k,:]
        p1 = waypts[k+1,:]
        v = p1 - p0
        vv = np.dot(v,v)
        if vv < 1e-12:
            continue
        w = p - p0
        alpha = np.dot(w,v)/vv
        alpha = np.clip(alpha, 0.0, 1.0)
        proj = p0 + alpha*v
        d2 = np.dot(p - proj, p - proj)
        if d2 < best_d2:
            best_d2 = d2
            best_pt = proj
            # arc-length of projection
            seg_len = np.linalg.norm(v)
            best_s = s_dist[k] + alpha*seg_len

    # wrap s in [0, track_length]
    track_length_local = s_dist[-1]
    while best_s > track_length_local:
        best_s -= track_length_local
    while best_s < 0:
        best_s += track_length_local

    return best_s, best_pt

# ============================================================
# Track construction from your control points
# ============================================================

def make_centerline_from_custom_track():
    """
    Reconstructs the track you defined with control points and cubic splines:
     - Build outer boundary loop
     - Build inner boundary loop
     - Match them by normalized arclength
     - Centerline = midpoint(inner, outer)
     - Smooth and resample uniformly
    Returns:
     tx, ty : arrays (centerline)
    """

    # ----- control points (from your MATLAB script) -----

    p = {
        1: np.array([542, 744]),
        2: np.array([978, 950]),
        3: np.array([883, 417]),
        4: np.array([ 40, 286]),
        5: np.array([229, 823]),
    }
    q = {
        1: np.array([635, 922]),
        2: np.array([978, 550]),
        3: np.array([341, 144]),
        4: np.array([ 40, 756]),
        5: np.array([433, 719]),
    }
    s_ = {
        1: np.array([613, 696]),
        2: np.array([895, 850]),
        3: np.array([843, 485]),
        4: np.array([118, 290]),
        5: np.array([203, 742]),
    }
    v = {
        1: np.array([702, 877]),
        2: np.array([895, 550]),
        3: np.array([315, 219]),
        4: np.array([118, 692]),
        5: np.array([401, 643]),
    }
    r = {
        1: np.array([824,1031]),
        2: np.array([947, 453]),
        3: np.array([134, 116]),
        4: np.array([126, 860]),
        5: np.array([497, 705]),
    }
    d_slp = {
        1: 0,
        2: 1,
        3: -0.5,
        4: 0,
        5: 0,
    }
    w = {
        1: np.array([822, 942]),
        2: np.array([873, 504]),
        3: np.array([200, 190]),
        4: np.array([155, 759]),
        5: np.array([497, 612]),
    }
    e_slp = {
        1: 0,
        2: 1,
        3: 0,
        4: 0,
        5: 0,
    }

    # Optional: uniformly scale all control points (direct multiply about origin)
    # Set `scale` to a value != 1.0 (e.g. 2.0) to enlarge, <1.0 to shrink.
    scale = 0.1  # change this value to apply scaling (set to 2 to double control-point coordinates)
    if scale != 1.0:
        for D in (p, q, s_, v, r, w):
            for k in list(D.keys()):
                D[k] = D[k].astype(float) * scale

    # slopes on "outer" boundaries
    d_1 = {}
    d_2 = {}
    for i in range(1,6):
        # default slope from line through p->q
        denom = (q[i][0] - p[i][0])
        if abs(denom) < 1e-12:
            d_1[i] = 0.0
        else:
            d_1[i] = (q[i][1] - p[i][1]) / denom
        d_2[i] = d_1[i]

    d_1[2] = 4
    d_2[2] = -2
    d_1[4] = 4
    d_2[4] = -4

    # slopes on "inner" boundaries
    e_1 = {}
    e_2 = {}
    for i in range(1,6):
        denom = (v[i][0] - s_[i][0])
        if abs(denom) < 1e-12:
            e_1[i] = 0.0
        else:
            e_1[i] = (v[i][1] - s_[i][1]) / denom
        e_2[i] = e_1[i]

    e_1[2] = 4
    e_2[2] = -4
    e_1[4] = 4
    e_2[4] = -4

    # number of samples per spline "piece"
    Nseg = 30

    outer_pts = []
    inner_pts = []

    # build the loops
    for i in range(1,6):
        ip1 = (i % 5) + 1  # i+1 with wrap 5->1

        # OUTER piece q{i} -> r{i}
        coef1 = splineinter(q[i][0], q[i][1], d_1[i],
                            r[i][0], r[i][1], d_slp[i])
        x0 = q[i][0]
        xspan = np.linspace(q[i][0], r[i][0], Nseg)
        yspan = poly3_eval(coef1, xspan, x0)
        outer_pts.append(np.column_stack((xspan, yspan)))

        # OUTER piece r{i} -> p{ip1}
        coef2 = splineinter(r[i][0], r[i][1], d_slp[i],
                            p[ip1][0], p[ip1][1], d_2[ip1])
        x0 = r[i][0]
        xspan = np.linspace(r[i][0], p[ip1][0], Nseg)
        yspan = poly3_eval(coef2, xspan, x0)
        outer_pts.append(np.column_stack((xspan, yspan)))

        # INNER piece v{i} -> w{i}
        coef3 = splineinter(v[i][0], v[i][1], e_1[i],
                            w[i][0], w[i][1], e_slp[i])
        x0 = v[i][0]
        xspan = np.linspace(v[i][0], w[i][0], Nseg)
        yspan = poly3_eval(coef3, xspan, x0)
        inner_pts.append(np.column_stack((xspan, yspan)))

        # INNER piece w{i} -> s{ip1}
        coef4 = splineinter(w[i][0], w[i][1], e_slp[i],
                            s_[ip1][0], s_[ip1][1], e_2[ip1])
        x0 = w[i][0]
        xspan = np.linspace(w[i][0], s_[ip1][0], Nseg)
        yspan = poly3_eval(coef4, xspan, x0)
        inner_pts.append(np.column_stack((xspan, yspan)))

    outer_pts = np.vstack(outer_pts)
    inner_pts = np.vstack(inner_pts)

    # parameterize outer and inner boundaries by normalized arclength
    sO, xO_s, yO_s = arclength_param(outer_pts)
    sI, xI_s, yI_s = arclength_param(inner_pts)

    # common param u in [0,1]
    Nu = 600
    u = np.linspace(0,1,Nu)

    x_outer_u = np.interp(u, sO, xO_s)
    y_outer_u = np.interp(u, sO, yO_s)

    x_inner_u = np.interp(u, sI, xI_s)
    y_inner_u = np.interp(u, sI, yI_s)

    x_center = 0.5*(x_outer_u + x_inner_u)
    y_center = 0.5*(y_outer_u + y_inner_u)

    # smooth (moving average window=5)
    def movmean(arr, win=5):
        # simple centered moving average with wrap padding
        pad = win//2
        arr_pad = np.pad(arr, (pad,pad), mode='wrap')
        cumsum = np.cumsum(arr_pad, dtype=float)
        res = (cumsum[win:] - cumsum[:-win]) / win
        return res

    x_center_s = movmean(x_center, win=5)
    y_center_s = movmean(y_center, win=5)

    # close loop
    x_center_s[-1] = x_center_s[0]
    y_center_s[-1] = y_center_s[0]

    # resample uniformly in arc length
    pts_center = np.column_stack((x_center_s, y_center_s))
    sC, xC_s, yC_s = arclength_param(pts_center)
    totalL = sC[-1]

    Nsamp = 500
    s_query = np.linspace(0,totalL,Nsamp)
    tx = np.interp(s_query, sC, xC_s)
    ty = np.interp(s_query, sC, yC_s)

    # final closure
    tx[-1] = tx[0]
    ty[-1] = ty[0]

    return tx, ty

# ============================================================
# Vehicle dynamics (bicycle model)
# ============================================================

def bicycle_dynamics(state, delta, ax_cmd, params):
    """
    state = [x, y, psi, vx, vy, r]
    delta = steering angle (rad)
    ax_cmd = longitudinal accel command (m/s^2)
    params has m, Iz, lf, lr, Cf, Cr
    """
    x, y, psi, vx, vy, r = state

    m   = params["m"]
    Iz  = params["Iz"]
    lf  = params["lf"]
    lr  = params["lr"]
    Cf  = params["Cf"]
    Cr  = params["Cr"]

    vx_safe = vx if vx >= 0.5 else 0.5

    # slip angles
    alpha_f = delta - np.arctan2(vy + lf*r, vx_safe)
    alpha_r =      - np.arctan2(vy - lr*r, vx_safe)

    # lateral forces
    Fyf = Cf * alpha_f
    Fyr = Cr * alpha_r

    # global kinematics
    x_dot   = vx*np.cos(psi) - vy*np.sin(psi)
    y_dot   = vx*np.sin(psi) + vy*np.cos(psi)
    psi_dot = r

    # body-frame dynamics
    vx_dot = ax_cmd + (-Fyf * np.sin(delta))/m + r*vy
    vy_dot = (Fyf * np.cos(delta) + Fyr)/m - r*vx
    r_dot  = (lf*Fyf * np.cos(delta) - lr*Fyr)/Iz

    return np.array([x_dot, y_dot, psi_dot, vx_dot, vy_dot, r_dot])

# ============================================================
# Main simulation
# ============================================================

def main():
    # ---- build track ----
    track_x, track_y = make_centerline_from_custom_track()

    # close loop
    track_x[-1] = track_x[0]
    track_y[-1] = track_y[0]

    # normals to generate "asphalt" ribbon for visualization
    dx = np.gradient(track_x)
    dy = np.gradient(track_y)
    tang = np.stack([dx, dy], axis=1)
    tang_norm = np.linalg.norm(tang, axis=1).reshape(-1,1)
    tang_norm[tang_norm < 1e-12] = 1e-12
    tang = tang / tang_norm
    normal = np.stack([-tang[:,1], tang[:,0]], axis=1)

    track_width = 4.0  # same logic as MATLAB
    left_x  = track_x + track_width*normal[:,0]
    left_y  = track_y + track_width*normal[:,1]
    right_x = track_x - track_width*normal[:,0]
    right_y = track_y - track_width*normal[:,1]

    waypts = np.column_stack((track_x, track_y))
    # arclength along centerline
    diffs = np.diff(waypts, axis=0)
    seglen = np.sqrt(np.sum(diffs**2, axis=1))
    s_dist = np.concatenate(([0.0], np.cumsum(seglen)))
    track_length = s_dist[-1]

    # ---- vehicle + controller params ----
    params = {
        "m": 150.0,
        "Iz": 20.0,
        "lf": 0.7,
        "lr": 0.7,
        "Cf": 800.0,
        "Cr": 800.0,
    }

    k_delta   = 2.0
    max_steer = np.deg2rad(25.0)

    vx_ref    = 12.0
    k_vx      = 2.0
    max_accel =  4.0
    max_brake = -6.0

    look_ahead = 6.0
    dt = 0.02

    # ---- initial state ----
    x0 = track_x[0]
    y0 = track_y[0]
    psi0 = np.arctan2(dy[0], dx[0])
    vx0  = 0.1
    vy0  = 0.0
    r0   = 0.0
    state = np.array([x0, y0, psi0, vx0, vy0, r0])

    s_progress = 0.0
    penalty_offtrack = 0.0

    Tend = track_length / max(vx_ref, 0.1) * 2

    traj_x = []
    traj_y = []

    # ---- plotting setup ----
    plt.ion()
    fig, ax = plt.subplots()
    fig.set_facecolor("white")
    ax.set_aspect("equal", adjustable="box")

    # asphalt ribbon
    road_poly_x = np.concatenate([left_x, right_x[::-1]])
    road_poly_y = np.concatenate([left_y, right_y[::-1]])
    road_patch = Polygon(
        np.column_stack([road_poly_x, road_poly_y]),
        closed=True,
        facecolor=(0.2,0.2,0.2),
        edgecolor="none",
        alpha=0.95
    )
    ax.add_patch(road_patch)

    # centerline
    ax.plot(track_x, track_y, 'w--', linewidth=1.0)

    # start/finish line (normal at index 0)
    sf_n = normal[0,:]
    sf_pt = waypts[0,:]
    ax.plot([sf_pt[0]-sf_n[0]*track_width, sf_pt[0]+sf_n[0]*track_width],
            [sf_pt[1]-sf_n[1]*track_width, sf_pt[1]+sf_n[1]*track_width],
            color='y', linewidth=3)

    # walls
    ax.plot(left_x, left_y, 'k', linewidth=2)
    ax.plot(right_x,right_y,'k', linewidth=2)

    # trajectory line (live update)
    traj_line, = ax.plot([], [], 'c', linewidth=2)

    # kart patch (triangle) – we rotate/translate each frame
    kart_size = 1.0
    kart_scale = 1.1
    # base body polygon (slightly rounded triangular kart)
    kart_shape_local = np.array([
        [ 1.6,  0.0],
        [-1.0,  0.7],
        [-1.0, -0.7]
    ]) * kart_size * kart_scale

    # body patch
    body_local = kart_shape_local.copy()
    body_patch = Polygon(body_local, closed=True, facecolor=(0.9,0.12,0.12),
                         edgecolor='k', linewidth=1.4, zorder=10)
    ax.add_patch(body_patch)

    # canopy (windshield) patch
    canopy_local = np.array([[0.45,0.18], [ -0.05,0.45], [ -0.35,0.05]]) * kart_size * kart_scale
    canopy_patch = Polygon(canopy_local, closed=True, facecolor=(0.2,0.6,1.0),
                           edgecolor='k', linewidth=0.9, zorder=12)
    ax.add_patch(canopy_patch)

    # four wheels (as circles) with offsets in body frame
    wheel_offsets_local = np.array([[0.9,-0.6], [-0.9,-0.6], [0.9,0.6], [-0.9,0.6]]) * kart_size * kart_scale
    wheel_radius = 0.28 * kart_size * kart_scale
    wheel_patches = []
    for _ in range(4):
        c = plt.Circle((0,0), wheel_radius, facecolor='black', edgecolor='k', linewidth=0.6, zorder=9)
        ax.add_patch(c)
        wheel_patches.append(c)

    # HUD text
    margin = 50
    ax.set_xlim(np.min(track_x)-margin, np.max(track_x)+margin)
    ax.set_ylim(np.min(track_y)-margin, np.max(track_y)+margin)
    info_txt = ax.text(
        np.min(track_x)-margin+10,
        np.max(track_y)+margin-10,
        f"Time: {0.0:.1f}s\nPenalty: {penalty_offtrack:.1f}",
        fontsize=12,
        fontweight='bold',
        color='black',
        bbox=dict(facecolor=(1,1,1,0.6), edgecolor='k')
    )

    ax.set_title("Mario Kart Python Demo (Your Track)")
    ax.set_xlabel("x [px-ish]")
    ax.set_ylabel("y [px-ish]")

    # ---- main sim loop ----
    t = 0.0
    offtrack_timer = 0.0

    # lap tracking: detect crossing of start/finish by s wrap
    laps_completed = 0
    last_s_progress = s_progress

    # runtime flag: set to False for baseline controller, True for time-optimal
    use_time_optimal_controller = True

    while t < Tend:
        x, y, psi, vx, vy, r_ = state  # r_ = yaw rate, unused directly below

        if use_time_optimal_controller:
            # Time-optimal controller
            delta, ax_cmd = time_optimal_controller(
                state, s_progress, s_dist, waypts,
                params, vx_ref, max_accel, max_brake,
                look_ahead, k_delta=k_delta, max_steer=max_steer,
                a_lat_max=6.0, nsamples=20
            )
        else:
            # Baseline controller (pure pursuit + speed PID)
            # pure-pursuit target s_target = s_progress + look_ahead
            s_target = s_progress + look_ahead
            if s_target > track_length:
                s_target -= track_length
            while s_target < 0:
                s_target += track_length
            p_target = interp_track(s_target, s_dist, waypts)

            dir_vec = p_target - np.array([x, y])
            desired_psi = np.arctan2(dir_vec[1], dir_vec[0])

            heading_err = angle_wrap(desired_psi - psi)
            delta = k_delta * heading_err
            delta = np.clip(delta, -max_steer, max_steer)

            ax_cmd = k_vx*(vx_ref - vx)
            ax_cmd = np.clip(ax_cmd, max_brake, max_accel)

        # Euler step
        xdot = bicycle_dynamics(state, delta, ax_cmd, params)
        state = state + xdot * dt

        # progress along lap
        s_progress, closest_pt = project_to_track(state[0:2], s_dist, waypts)

        # off-track penalty
        dist_center = np.linalg.norm(state[0:2] - closest_pt)
        if dist_center > track_width:
            penalty_offtrack += (dist_center - track_width)*dt
            offtrack_timer = 0.2
        else:
            offtrack_timer = max(0.0, offtrack_timer - dt)

        # store trajectory
        traj_x.append(state[0])
        traj_y.append(state[1])

        # detect crossing of finish line (wrap from high s to low s)
        if (last_s_progress > track_length * 0.9) and (s_progress < track_length * 0.1) and (t > 1.0):
            laps_completed += 1
            print(f"Finish line crossed. Laps completed = {laps_completed} at t={t:.2f}s")
            break

        last_s_progress = s_progress

        # ---- update drawing ----
        # rotate + translate kart triangle
        c = np.cos(state[2])
        s = np.sin(state[2])
        Rmat = np.array([[c, -s],
                         [s,  c]])
        # body
        kart_world = (Rmat @ body_local.T).T + state[0:2]
        body_patch.set_xy(kart_world)
        # canopy
        canopy_world = (Rmat @ canopy_local.T).T + state[0:2]
        canopy_patch.set_xy(canopy_world)
        # wheels
        for i, off in enumerate(wheel_offsets_local):
            wp = (Rmat @ off) + state[0:2]
            wheel_patches[i].center = (wp[0], wp[1])

        if offtrack_timer > 0:
            body_patch.set_facecolor((1,1,0))  # flash yellow
        else:
            body_patch.set_facecolor((0.9,0.12,0.12))  # normal red

        traj_line.set_xdata(traj_x)
        traj_line.set_ydata(traj_y)

        controller_type = "Time-optimal" if use_time_optimal_controller else "Baseline"
        #info_txt.set_text(f"Time: {t:.1f}s\nPenalty: {penalty_offtrack:.1f}\nController: {controller_type}\nTarget speed: {vx_ref:.1f} m/s")
        info_txt.set_text(
            f"Time: {t:.1f}s\n"
            f"Penalty: {penalty_offtrack:.1f}\n"
            f"Controller: {controller_type}\n"
            f"Target speed: {vx_ref:.1f} m/s\n"
            f"Speed v: {vx:5.2f} m/s\n"
            f"Accel ax: {ax_cmd:6.2f} m/s²\n"
            f"Steer δ: {np.rad2deg(delta):5.1f} deg\n"
        )
        plt.pause(0.001)  # let matplotlib update GUI

        t += dt

    print("Lap complete!")
    print(f"Total off-track penalty = {penalty_offtrack:.3f}")

    plt.ioff()
    plt.show()

def curvature_at_s(s, s_dist, waypts, ds=1.0):
    """Estimate curvature kappa at arc position s using three-point circle method.
    Uses interp_track which wraps s automatically. ds is an arc-length offset.
    Returns unsigned curvature (>=0).
    """
    p1 = interp_track(s - ds, s_dist, waypts)
    p2 = interp_track(s, s_dist, waypts)
    p3 = interp_track(s + ds, s_dist, waypts)

    a = np.linalg.norm(p2 - p1)
    b = np.linalg.norm(p3 - p2)
    c = np.linalg.norm(p3 - p1)
    area = 0.5 * abs(np.cross(p2 - p1, p3 - p1))
    denom = a * b * c
    if denom < 1e-9:
        return 0.0
    kappa = 4.0 * area / denom
    return kappa


def vmax_from_lateral_acc(kappa, a_lat_max):
    """Max speed satisfying v^2 * |kappa| <= a_lat_max."""
    kabs = abs(kappa)
    if kabs < 1e-12:
        return 1e6
    return np.sqrt(max(a_lat_max / kabs, 0.0))

####################################################################################

def time_optimal_controller(state, s_progress, s_dist, waypts,
                            params, vx_ref, max_accel, max_brake,
                            look_ahead, k_delta=2.0, max_steer=0.436,
                            a_lat_max=6.0, nsamples=20):
    """
    Time-optimal controller using a sampling-based MPC (CEM-style update).

    Offline part (cached on first call or when track length changes):
    1) Smooth/shift a centerline to get an "optimized" reference line (opt_pts)
    2) Compute curvature along opt_pts (kappa_opt)
    3) Build a speed profile along the track (v_prof_opt) using curvature limit + braking feasibility
    4) Compute tangents along opt_pts (tangents)
    5) Store a half-width-like bound (half_width) used by online wall soft-penalty

    Online part (each control call):
    1) Use current progress s_progress to pick a current index i_cur on the track
    2) Preview upcoming curvature to adapt reference point spacing and accel cap
    3) Sample many candidate control sequences U = [delta, ax] over horizon H
    4) Roll out a simplified kinematic bicycle model for all samples
    5) Score each sample with costs (tracking, heading, speed, wall, control effort, progress reward)
    6) Keep elite samples and update distribution parameters (mu, std)
    7) Output the first control action (delta_cmd, ax_cmd)

    Safety control:
    1) Launch override forces acceleration below a speed threshold and clamps steering magnitude
    """
    # Inputs summary (first appearance explanation)
    # state: current vehicle state vector [x, y, yaw, v_long, v_lat_body, yaw_rate]
    # s_progress: current arc-length progress along centerline (meters or pixels-units in your sim)
    # s_dist: array of cumulative arc-length values for each waypoint index along the centerline
    # waypts: Nx2 array of centerline waypoint coordinates
    # params: vehicle parameter dict; here only lf and lr are used to get wheelbase_L
    # vx_ref: desired top/reference speed used to build an offline speed target profile
    # max_accel: maximum allowed longitudinal acceleration command (upper bound for ax)
    # max_brake: maximum allowed braking command (negative lower bound for ax)
    # look_ahead: unused in this controller (kept for fixed interface)
    # k_delta: unused in this controller (kept for fixed interface)
    # max_steer: maximum allowed steering angle command magnitude (rad)
    # a_lat_max: lateral acceleration limit used both in rollout steering clamp and offline speed profile
    # nsamples: number of sampled control sequences per MPC iteration

    # NOTE: look_ahead, k_delta are intentionally unused (kept for fixed interface)

    # Configuration dictionary controlling offline smoothing, MPC sampling, and cost weights.
    CFG = {
        # Offline cache
        "smooth_iters": 800,               # Number of rubber-band smoothing iterations for opt_pts
        "smooth_alpha": 0.6,               # Smoothing strength (blend current point toward neighbor midpoint)
        "track_half_width_init": 4.0,      # Max lateral offset allowed for opt_pts relative to original centerline

        # MPC
        "dt": 0.04,                        # MPC rollout time step (seconds)
        "H": 50,                           # MPC planning horizon length (number of steps)
        "N": nsamples,                     # Number of sampled control sequences per iteration
        "I": 3,                            # Number of CEM iterations (sample -> elite -> update) per control call
        "elite_frac": 0.05,                # Fraction of samples treated as elites

        # Noise
        "std_delta": 0.15,                 # Initial sampling std for steering (rad)
        "std_ax": 2.0,                     # Initial sampling std for longitudinal accel (m/s^2)

        # Cost weights (only used ones)
        "w_cte": 10.0,                    # Weight for lateral tracking error squared
        "w_psi": 10.0,                     # Weight for heading error squared
        "w_v": 1.0,                       # Weight for speed tracking error squared
        "w_u_delta": 0.1,                  # Weight for steering magnitude squared
        "w_prog": 300.0,                    # Reward weight for forward progress (subtracts from cost)

        # Wall penalty
        "w_wall": 10000.0,                  # Weight for soft wall violation penalty
        "wall_soft": 0.2,                  # Soft margin: reduce effective half_width before penalizing
        "wall_pow": 3.0,                   # Exponent for wall penalty growth

        # Model / limits
        "plan_max_lat_acc": a_lat_max,     # Lateral acceleration limit used to clamp steering in rollout
        "wheelbase_L": params["lf"] + params["lr"],  # Effective wheelbase used in kinematic update

        # Preview / reference spacing (index-based, keep architecture)
        "curv_preview_start_idx": 1,       # Start offset from i_cur for curvature preview window
        "curv_preview_count": 20,          # Number of points in curvature preview window
        "lh_k_gain": 1.5,                  # Gain mapping future curvature to smaller index step (denser refs)
        "idx_step_min": 1,                 # Minimum reference index step per MPC step
        "idx_step_max": 50,                # Maximum reference index step per MPC step

        # Debug
        "DEBUG": True,                     # Enables periodic prints
        "DEBUG_EVERY_N_CALLS": 10,         # Print every N controller calls
    }

    # Offline helper: build smoothed path, curvature, speed profile, tangents.
    def build_offline_cache(center_pts, vx_ref_local, a_lat_max_local):
        # center_pts: Nx2 centerline points used as the baseline geometry
        # vx_ref_local: upper bound for the offline target speed profile
        # a_lat_max_local: lateral acceleration limit used to derive curvature-based speed

        n = len(center_pts)  # Number of points along the track

        # sim_lat_acc: lateral accel used in offline speed limit computation (aggressive scaling)
        sim_lat_acc = float(a_lat_max_local) * 1.5

        # sim_brake: braking magnitude used in offline backward feasibility pass (negative value)
        sim_brake = -float(a_lat_max_local) * 1.5

        # opt_pts: smoothed/shifted version of center_pts used as the reference line
        opt_pts = np.copy(center_pts)

        # max_offset: maximum allowed displacement magnitude from original centerline at each point
        max_offset = float(CFG["track_half_width_init"])

        # Rubber-band smoothing: iteratively pull each point toward neighbor midpoint
        for iter_id in range(int(CFG["smooth_iters"])):
            # iter_id: loop counter for smoothing iterations
            for i in range(n):
                # i: current point index
                ip = (i - 1) % n              # ip: previous index (wrap-around)
                inx = (i + 1) % n             # inx: next index (wrap-around)

                # mid: midpoint of the neighboring points on the current opt_pts
                mid = 0.5 * (opt_pts[ip] + opt_pts[inx])

                # cand: candidate new point after smoothing update
                cand = (1.0 - float(CFG["smooth_alpha"])) * opt_pts[i] + float(CFG["smooth_alpha"]) * mid

                # d: displacement vector from original centerline point to candidate point
                d = cand - center_pts[i]

                # dn: displacement magnitude used to enforce max_offset constraint
                dn = float(np.linalg.norm(d))

                # Clamp candidate back to a circle of radius max_offset around center_pts[i]
                if dn > max_offset and dn > 1e-12:
                    cand = center_pts[i] + (d / dn) * max_offset

                opt_pts[i] = cand

        # kappa: curvature estimate at each opt_pts index
        kappa = np.zeros(n, dtype=float)

        # Curvature computation using triangle area formulation from three consecutive points
        for i in range(n):
            ip = (i - 1) % n
            inx = (i + 1) % n
            p1 = opt_pts[ip]    # p1: previous point
            p2 = opt_pts[i]     # p2: current point
            p3 = opt_pts[inx]   # p3: next point

            # area2: twice the triangle area formed by (p1,p2,p3) in 2D
            area2 = float(abs(np.cross(p2 - p1, p3 - p1)))

            # sides: product of edge lengths used as curvature denominator
            sides = float(
                np.linalg.norm(p2 - p1) *
                np.linalg.norm(p3 - p2) *
                np.linalg.norm(p3 - p1)
            )

            # kappa[i]: unsigned curvature approximation
            kappa[i] = 2.0 * area2 / (sides + 1e-9)

        # v_lim: curvature-based speed limit, capped by vx_ref_local
        v_lim = np.full(n, float(vx_ref_local), dtype=float)

        # mask: indices where curvature is meaningful enough to apply a curvature speed limit
        mask = kappa > 1e-6

        # Apply v <= sqrt(sim_lat_acc / kappa) where kappa is non-negligible
        v_lim[mask] = np.minimum(float(vx_ref_local), np.sqrt(sim_lat_acc / kappa[mask]))

        # v_prof: final offline speed profile after braking feasibility backward pass
        v_prof = v_lim.copy()

        # Backward pass enforces that future speed reductions are achievable given sim_brake
        for pass_id in range(2):
            # pass_id: small number of passes to strengthen feasibility around wrap boundaries
            for i in range(n - 1, -1, -1):
                inx = (i + 1) % n

                # ds: distance between consecutive reference points
                ds = float(np.linalg.norm(opt_pts[inx] - opt_pts[i]))

                # v_feas: max feasible speed at i that can brake to v_prof[inx] over distance ds
                v_feas = float(np.sqrt(max(v_prof[inx] ** 2 + 2.0 * abs(sim_brake) * ds, 0.0)))

                v_prof[i] = min(float(v_prof[i]), v_feas)

        # tang: unit tangent vectors along opt_pts (same length as opt_pts)
        tang = np.zeros_like(opt_pts)

        for i in range(n):
            j = (i + 1) % n
            seg = opt_pts[j] - opt_pts[i]  # seg: forward difference vector
            tang[i] = seg / (float(np.linalg.norm(seg)) + 1e-9)

        # half_width: returned bound used later to define a soft wall region in online cost
        half_width = max_offset

        return opt_pts, tang, kappa, v_prof, half_width

    # Online helper: roll out the kinematic model for all samples in a vectorized batch.
    def rollout_batch_vectorized(x0, u_seq, dt_local):
        # x0: tuple of batched initial states (x_vec, y_vec, psi_vec, v_vec), each shape (N,)
        # u_seq: sampled control sequences, shape (N, H, 2), controls are [delta, ax]
        # dt_local: rollout time step used in MPC simulation

        x_vec, y_vec, psi_vec, v_vec = x0  # batched state vectors for all samples

        n_samples, horizon, n_controls = u_seq.shape
        # n_samples: number of rollouts (equals N)
        # horizon: planning horizon length (equals H)
        # n_controls: control dimension (2: steering delta and acceleration ax)

        # Histories store the entire predicted trajectory for each sample to evaluate costs
        x_hist = np.zeros((n_samples, horizon), dtype=float)
        y_hist = np.zeros((n_samples, horizon), dtype=float)
        psi_hist = np.zeros((n_samples, horizon), dtype=float)
        v_hist = np.zeros((n_samples, horizon), dtype=float)

        wheelbase_L = float(CFG["wheelbase_L"])       # wheelbase_L: wheelbase for yaw-rate update
        max_lat_acc = float(CFG["plan_max_lat_acc"])  # max_lat_acc: lateral accel limit for steering clamp

        for t in range(horizon):
            # t: time step index inside the MPC horizon

            delta = u_seq[:, t, 0]  # delta: steering samples at time t, shape (N,)
            ax = u_seq[:, t, 1]     # ax: acceleration samples at time t, shape (N,)

            # max_eff_delta: speed-dependent steering clamp derived from lateral acceleration limit
            # This enforces approximately: v^2 * delta / L <= max_lat_acc
            max_eff_delta = (max_lat_acc * wheelbase_L) / np.maximum(v_vec * v_vec, 2.0)

            # delta_eff: steering actually applied in rollout after clamp
            delta_eff = np.clip(delta, -max_eff_delta, max_eff_delta)

            # Kinematic bicycle-like update (small-angle approximation in delta usage)
            psi_vec = psi_vec + (v_vec * delta_eff / wheelbase_L) * dt_local
            x_vec = x_vec + v_vec * np.cos(psi_vec) * dt_local
            y_vec = y_vec + v_vec * np.sin(psi_vec) * dt_local
            v_vec = np.maximum(v_vec + ax * dt_local, 0.0)  # prevent negative speed in rollout

            x_hist[:, t] = x_vec
            y_hist[:, t] = y_vec
            psi_hist[:, t] = psi_vec
            v_hist[:, t] = v_vec

        return x_hist, y_hist, psi_hist, v_hist

    # Safety/math helper from your main codebase
    # angle_wrap: wraps an angle to [-pi, pi] to avoid discontinuities
    # It is expected to exist in the global scope, as in your full script.
    # e_psi uses it later.

    # Input state unpacking (first appearance explanation)
    pos_x, pos_y, yaw, v_long, v_lat_body, yaw_rate = state
    # pos_x: current global x position
    # pos_y: current global y position
    # yaw: current heading angle in global frame (rad)
    # v_long: current longitudinal speed in body frame (m/s)
    # v_lat_body: current lateral speed in body frame (m/s), unused by this controller
    # yaw_rate: current yaw rate (rad/s), unused by this controller

    # center_pts: Nx2 array of centerline points used by this controller
    center_pts = np.asarray(waypts, dtype=float)

    # center_s: length-N array of cumulative arc-length along centerline
    center_s = np.asarray(s_dist, dtype=float)

    # n_pts: number of points in center_pts
    n_pts = int(len(center_pts))

    # track_len: total track length from s_dist
    track_len = float(center_s[-1])

    # Offline initialization and caching
    need_init = (not hasattr(time_optimal_controller, "initialized")) or (getattr(time_optimal_controller, "n_pts", None) != n_pts)
    # need_init: true if first call or the track resolution changed

    if need_init:
        opt_pts, tangents, kappa_opt, v_prof_opt, half_width = build_offline_cache(center_pts, vx_ref, a_lat_max)
        # opt_pts: smoothed reference path points
        # tangents: unit tangents along opt_pts
        # kappa_opt: curvature estimate along opt_pts
        # v_prof_opt: offline target speed profile along opt_pts
        # half_width: distance used as a soft track half-width bound in wall cost

        time_optimal_controller.cache = (opt_pts, tangents, kappa_opt, v_prof_opt, half_width)

        time_optimal_controller.mu = np.zeros((int(CFG["H"]), 2), dtype=float)
        # mu: mean control sequence used to sample U; shape (H, 2)

        time_optimal_controller.rng = np.random.default_rng(42)
        # rng: random number generator used for sampling

        time_optimal_controller.cnt = 0
        # cnt: counts how many times the controller has been called (for debug printing)

        time_optimal_controller.n_pts = n_pts
        time_optimal_controller.initialized = True

    opt_pts, tangents, kappa_opt, v_prof_opt, half_width = time_optimal_controller.cache

    mu = time_optimal_controller.mu
    # mu: warm-started mean action sequence (H,2) used by CEM sampling

    rng = time_optimal_controller.rng
    # rng: generator used to sample candidate control sequences

    time_optimal_controller.cnt += 1

    # Online MPC constants derived from CFG
    dt_local = float(CFG["dt"])  # dt_local: timestep for MPC rollout
    H = int(CFG["H"])            # H: horizon length
    N = int(CFG["N"])            # N: number of sampled sequences per CEM iteration
    I = int(CFG["I"])            # I: number of CEM iterations
    elite_num = max(1, int(float(CFG["elite_frac"]) * N))
    # elite_num: number of best sequences used to update mu and std

    # Warm start shifts previous solution forward one step
    mu[:-1] = mu[1:]
    mu[-1] = 0.0

    # Localization: map s_progress to a current waypoint index i_cur
    cur_s = float(s_progress) % track_len
    # cur_s: wrapped progress value in [0, track_len)

    i_cur_raw = int(np.searchsorted(center_s, cur_s, side="left"))
    # i_cur_raw: first index where center_s[index] >= cur_s

    i_cur = 0 if i_cur_raw >= n_pts else i_cur_raw
    # i_cur: current index clamped to [0, n_pts-1]

    # Preview curvature ahead to adapt index spacing and accel caps
    preview_start = int(i_cur) + int(CFG["curv_preview_start_idx"])
    # preview_start: first index used for curvature preview window

    preview_count = int(CFG["curv_preview_count"])
    # preview_count: number of indices included in the preview window

    preview_idxs = (preview_start + np.arange(preview_count, dtype=int)) % n_pts
    # preview_idxs: wrapped indices of the preview window

    future_kappa = float(np.max(np.abs(kappa_opt[preview_idxs])))
    # future_kappa: maximum curvature magnitude over the preview window

    # Dynamic reference spacing: choose how far the reference advances per MPC step
    dist_step = float(np.linalg.norm(opt_pts[(i_cur + 1) % n_pts] - opt_pts[i_cur])) + 1e-9
    # dist_step: distance between consecutive opt_pts used to convert meters to index steps

    v_for_ref = max(float(v_long), 5.0)
    # v_for_ref: speed used to avoid too-small spacing at low speeds

    idx_step_float = (v_for_ref * dt_local) / dist_step / (1.0 + float(CFG["lh_k_gain"]) * future_kappa)
    # idx_step_float: desired index advance per MPC timestep
    # Higher curvature increases denominator and reduces index step (denser reference points)

    idx_step = int(np.clip(
        int(round(idx_step_float)),
        int(CFG["idx_step_min"]),
        int(CFG["idx_step_max"])
    ))
    # idx_step: final integer reference step size within [idx_step_min, idx_step_max]

    step_idx = (np.arange(1, H + 1, dtype=int) * idx_step + i_cur) % n_pts
    # step_idx: indices of reference points for each horizon step, relative to current index

    ref_pts = opt_pts[step_idx]
    # ref_pts: (H,2) reference positions along opt_pts for each horizon step

    ref_tans = tangents[step_idx]
    # ref_tans: (H,2) reference tangents for each horizon step

    ref_vs = v_prof_opt[step_idx]
    # ref_vs: (H,) target speed profile values aligned with the same step_idx

    # std: sampling standard deviation for [delta, ax]
    std = np.array([float(CFG["std_delta"]), float(CFG["std_ax"])], dtype=float)

    best_cost_final = float("inf")
    # best_cost_final: best (minimum) cost from the last sampling iteration, for debug prints

    # Online MPC loop: Cross-Entropy Method (CEM)
    for it in range(I):
        # it: CEM iteration index

        # U: sampled control sequences from a Gaussian around mu, shape (N, H, 2)
        U = rng.normal(loc=mu, scale=std, size=(N, H, 2))

        # Steering bounds: clamp sampled deltas within physical max_steer
        U[..., 0] = np.clip(U[..., 0], -float(max_steer), float(max_steer))

        # ax_cap: speed/curvature-dependent upper accel cap to reduce overshoot in turns
        ax_cap = max(float(max_accel) * 0.5, float(max_accel) / (1.0 + 1.5 * future_kappa))

        # Accel bounds: allow braking down to max_brake and accelerate up to ax_cap
        U[..., 1] = np.clip(U[..., 1], float(max_brake), float(ax_cap))

        # Batched initial conditions for all N rollouts
        x0 = np.full(N, float(pos_x), dtype=float)
        y0 = np.full(N, float(pos_y), dtype=float)
        psi0 = np.full(N, float(yaw), dtype=float)
        v0 = np.full(N, max(float(v_long), 0.0), dtype=float)

        # Rollout predicted trajectories for all samples
        xh, yh, psih, vh = rollout_batch_vectorized((x0, y0, psi0, v0), U, dt_local)

        # Tracking error computation in a tangent-normal frame
        dx = xh - ref_pts[None, :, 0]
        dy = yh - ref_pts[None, :, 1]
        tx = ref_tans[None, :, 0]
        ty = ref_tans[None, :, 1]

        # e_lat: signed lateral error relative to reference tangent
        e_lat = tx * dy - ty * dx

        # ref_psi: reference heading computed from tangent direction
        ref_psi = np.arctan2(ty, tx)

        # e_psi: wrapped heading error between predicted yaw and reference heading
        e_psi = angle_wrap(psih - ref_psi)

        # Wall soft penalty:
        # limit: effective half width before penalty starts (half_width reduced by wall_soft)
        limit = float(half_width) - float(CFG["wall_soft"])

        # wall_dist: amount beyond the soft wall region (0 inside, positive outside)
        wall_dist = np.maximum(0.0, np.abs(e_lat) - limit)

        # wall_pen: penalty that grows with wall_dist^wall_pow
        wall_pen = float(CFG["w_wall"]) * (wall_dist ** float(CFG["wall_pow"]))

        # Cost terms:
        # 1) lateral tracking error squared
        # 2) heading error squared
        # 3) speed tracking error squared relative to ref_vs
        # 4) wall soft penalty
        # 5) steering effort squared
        # 6) progress reward: subtract sum(vh*dt) so higher forward speed lowers total cost
        costs = (
            float(CFG["w_cte"]) * np.sum(e_lat ** 2, axis=1) +
            float(CFG["w_psi"]) * np.sum(e_psi ** 2, axis=1) +
            float(CFG["w_v"]) * np.sum((vh - ref_vs[None, :]) ** 2, axis=1) +
            np.sum(wall_pen, axis=1) +
            float(CFG["w_u_delta"]) * np.sum(U[..., 0] ** 2, axis=1) -
            float(CFG["w_prog"]) * np.sum(vh * dt_local, axis=1)
        )

        elite_idx = np.argsort(costs)[:elite_num]
        # elite_idx: indices of the best elite_num sequences

        best_cost_final = float(np.min(costs))

        # Update sampling distribution from elites (panic logic removed)
        mu = 0.5 * mu + 0.5 * np.mean(U[elite_idx], axis=0)
        std = 0.5 * std + 0.5 * (np.std(U[elite_idx], axis=0) + 1e-6)

    # Persist updated mean sequence for warm start on next call
    time_optimal_controller.mu = mu

    # Output only the first action of the optimized sequence
    delta_cmd = float(mu[0, 0])  # delta_cmd: steering command (rad)
    ax_cmd = float(mu[0, 1])     # ax_cmd: longitudinal acceleration command (m/s^2)

    # Safety control / launch logic:
    # Below a speed threshold, force strong acceleration and limit steering magnitude.
    if float(v_long) < 5.0:
        ax_cmd = float(max_accel)
        delta_cmd = float(np.clip(delta_cmd, -0.2, 0.2))

        if bool(CFG["DEBUG"]) and (time_optimal_controller.cnt % int(CFG["DEBUG_EVERY_N_CALLS"]) == 0):
            print(
                f"[LAUNCH] Force Accel v={float(v_long):.1f} "
                f"u=({np.rad2deg(delta_cmd):.1f}, {ax_cmd:.1f})"
            )
    else:
        if bool(CFG["DEBUG"]) and (time_optimal_controller.cnt % int(CFG["DEBUG_EVERY_N_CALLS"]) == 0):
            print(
                f"[MPC] v={float(v_long):.1f} k={future_kappa:.2f} cost={best_cost_final:.0f} "
                f"u=({np.rad2deg(delta_cmd):.1f}, {ax_cmd:.1f})"
            )

    return delta_cmd, ax_cmd
# ============================================================
# run
# ============================================================

if __name__ == "__main__":
    main()